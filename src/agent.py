"""Part E: the care agent (Perceive -> Reason -> Act -> Observe) with tools and memory.

Rule table (documented in docs/agent_report.md, implemented in ``_plan``):

| # | condition (checked in this order)                                   | tools called                                              |
|---|---------------------------------------------------------------------|-----------------------------------------------------------|
| R0 | message empty or whitespace only                                   | none: polite refusal                                      |
| R1 | message contains an ORD... token that is not ORD + exactly 6 digits | none: polite refusal                                      |
| R2 | asks for remembered facts (my name / which order / remind me)      | none: answer from key facts [MEMORY]                      |
| R3 | asks what was said earlier (what did I ask / earlier / before)     | vector-memory recall, then search_policy on the recalled question; answer from the recalled turn [MEMORY] |
| R4 | contains a well-formed order ID (any class)                        | get_order_details; if found: check_delay_compensation, predict_refund_risk; plus search_policy when the class is a non-delay complaint (missing item, food quality, payment, refund) and no delay words |
| R4b| R4 but get_order_details returns an error (not found)              | only get_order_details: polite refusal                    |
| R5 | no order ID, a remembered order ID, and the message is about lateness or compensation | get_order_details, check_delay_compensation on the remembered order |
| R6 | greeting / self-introduction with no question or complaint         | none: greet from key facts [MEMORY]                       |
| R7 | anything else (policy question or complaint)                       | search_policy; refuse with "No policy found..." below MIN_SCORE |
"""
from __future__ import annotations

import re

from src.llm import MIN_SCORE, NO_ANSWER, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import check_delay_compensation, get_order_details, predict_refund_risk, search_policy

ORDER_TOKEN = re.compile(r"\bORD\d\w*", re.I)
VALID_ID = re.compile(r"^ORD\d{6}$")
LATENESS = re.compile(r"\b(late|later|delay\w*|compensat\w*|credit|wait\w*|long wait|reached after|took (so )?long|"
                      r"never reached|not arrived|get anything|what do i get)\b", re.I)
FACTS_Q = re.compile(r"\b(what('s| is) my name|my name\?|which order|remind me)\b", re.I)
RECALL_Q = re.compile(r"\b(what did i (ask|say)|earlier|previously|before about|asked about)\b", re.I)
GREETING = re.compile(r"^\s*(hi|hello|hey|good (morning|evening|afternoon))\b|\b(i am|i'm|my name is)\s+[A-Z]", re.I)
NON_DELAY_COMPLAINTS = {"wrong_or_missing_item", "food_quality", "payment_failure", "refund_status"}


def _entry(thought, action, action_input, observation) -> dict:
    return {"thought": thought, "action": action, "action_input": action_input, "observation": observation}


def _compensation_text(d: dict, c: dict) -> str:
    base = (f"Order {d['order_id']} was promised in {d['promised_eta_min']} minutes and delivered in "
            f"{d['actual_delivery_min']} minutes, a delay of {c['delay_min']} minutes.")
    if c["compensation_inr"] > 0:
        return (base + f" Under policy P01 this earns a INR {c['compensation_inr']} wallet credit, added automatically "
                "within 24 hours, so you do not need to request it.")
    if c["delay_min"] > 0:
        return base + " Policy P01 gives a credit only from 30 minutes late, so the compensation is INR 0."
    return base + " It arrived on time, so under policy P01 the compensation is INR 0."


def run_agent(message: str, session: Memory | None = None) -> dict:
    """Run one turn. Returns {"answer", "trace", "tools_called", ...}; every trace entry has
    thought / action / action_input / observation."""
    session = session if session is not None else Memory()
    text = message if isinstance(message, str) else ""
    trace: list[dict] = []
    tools_called: list[str] = []

    def call(thought, fn, arg):
        obs = fn(arg)
        tools_called.append(fn.__name__)
        trace.append(_entry(thought, fn.__name__, arg, obs))
        return obs

    # ------------------------------------------------------------ Perceive
    tokens = [t for t in ORDER_TOKEN.findall(text)]
    perceived = {"text": text, "order_ids": [t.upper() for t in tokens if VALID_ID.fullmatch(t.upper())],
                 "malformed_ids": [t for t in tokens if not VALID_ID.fullmatch(t.upper())],
                 "category": None, "confidence": None}
    if text.strip():
        perceived["category"], perceived["confidence"] = classify_ticket(text)
    turn = session.add_user(text)
    recalled = session.recall(text, k=2, before_turn=turn) if text.strip() else []

    def finish(answer, thought, rule, chunks=None):
        session.add_ai(answer)
        trace.append(_entry(thought, "respond", {"rule": rule, "context_sources": [c.get("source") for c in (chunks or [])]},
                            answer))
        return {"answer": answer, "trace": trace, "tools_called": tools_called, "rule": rule, "thought": thought,
                "category": perceived["category"], "confidence": perceived["confidence"],
                "order_id": (perceived["order_ids"] or [None])[0], "turn": turn, "recalled": recalled,
                "key_facts": dict(session.key_facts), "memory": session.buffer_stats(),
                "prompt": prompt_holder.get("prompt")}

    prompt_holder: dict = {}

    def llm(chunks, thought, rule):
        mem_chunks = [{"source": "MEMORY", "kind": "memory", "text": "Key facts: " + session.facts_text()}]
        mem_chunks += [{"source": "MEMORY", "kind": "memory", "text": f"Recalled turn {r['turn']} "
                        f"(similarity {r['score']:.3f}): {r['text']}"} for r in recalled]
        all_chunks = chunks + [c for c in mem_chunks if c["text"] not in {x["text"] for x in chunks}]
        prompt = build_prompt(text, all_chunks, session.history_for_prompt(), sufficient=bool(chunks))
        prompt_holder["prompt"] = prompt
        return finish(mock_llm(prompt), thought, rule, all_chunks)

    # -------------------------------------------------------------- Reason
    if not text.strip():
        t = "The message is empty, so there is nothing to act on; refuse politely without calling a tool."
        trace.append(_entry(t, "none", None, "validation failed: empty message"))
        return finish("Sorry, your message was empty. Please tell me how I can help with your order.", t, "R0")
    if perceived["malformed_ids"]:
        bad = perceived["malformed_ids"][0]
        t = f"{bad} is not ORD followed by exactly six digits; validate before acting, so no tool is called."
        trace.append(_entry(t, "none", bad, "validation failed: malformed order ID"))
        return finish(f"Sorry, {bad} does not look like a valid order ID. Order IDs are ORD followed by six digits "
                      "(for example ORD000123). Please check it and send it again.", t, "R1")
    if FACTS_Q.search(text):
        t = "The customer asks about facts they told me earlier; answer from the key-facts memory, no tool needed."
        name, oid, city = session.fact("name", "not shared yet"), session.fact("last_order_id", "none yet"), session.fact("city", "unknown")
        trace.append(_entry(t, "memory.key_facts", None, dict(session.key_facts)))
        return llm([{"source": "MEMORY", "kind": "memory", "text": f"Your name is {name} (from {city}) and the order you "
                     f"complained about is {oid}."}], t, "R2")
    if RECALL_Q.search(text) and recalled:
        best = recalled[0]
        t = f"The customer asks about an earlier question; recall similar past turns from vector memory (best: turn {best['turn']})."
        trace.append(_entry(t, "memory.recall", {"query": text, "k": 2}, recalled))
        policy = search_policy(best["text"])
        tools_called.append("search_policy")
        trace.append(_entry("Look up the policy for the recalled question so the reminder is useful.", "search_policy",
                            best["text"], policy))
        top = policy["results"][0]
        follow = (f" The answer came from policy {top['policy_id']}." if top["score"] >= MIN_SCORE else "")
        return llm([{"source": "MEMORY", "kind": "memory", "text": f"Earlier, in turn {best['turn']} (similarity "
                     f"{best['score']:.3f}), you asked: \"{best['text']}\"{follow}"}], t, "R3")

    order_id = perceived["order_ids"][0] if perceived["order_ids"] else None
    remembered = session.fact("last_order_id")
    about_delay = bool(LATENESS.search(text))
    if order_id or (remembered and about_delay):
        oid = order_id or remembered
        rule = "R4" if order_id else "R5"
        t = (f"Message has order ID {oid}; look it up and apply P01 regardless of class ({perceived['category']})."
             if order_id else f"No ID in the message, but it is about lateness/compensation and I remember {oid}.")
        # ---------------------------------------------------------- Act
        d = call(t, get_order_details, oid)
        if "error" in d:
            t2 = "get_order_details returned an error, so no other tool is called; refuse politely."
            return finish(f"Sorry, I could not find order {oid}. Please check the order ID in your app and send it "
                          "again, and I will look into it right away.", t2, "R4b")
        c = call("Order found; apply policy P01 to its delay.", check_delay_compensation, oid)
        chunks = [{"source": "P01", "kind": "tool", "text": _compensation_text(d, c)}]
        if order_id:
            r = call("A valid order ID is present; score its refund risk for the care team.", predict_refund_risk, oid)
            chunks.append({"source": "P12", "kind": "tool", "text": f"Refund risk {r['risk_probability']:.3f} "
                           f"(threshold {r['threshold']}): {'high, human review' if r['is_high_risk'] else 'normal'}."})
            if perceived["category"] in NON_DELAY_COMPLAINTS and not about_delay:
                p = call(f"Class {perceived['category']} is a non-delay complaint; also fetch the matching policy.",
                         search_policy, text)
                top = p["results"][0]
                if top["score"] >= MIN_SCORE:
                    chunks.insert(0, {"source": top["policy_id"], "kind": "policy", "text": top["text"]})
        # ------------------------------------------------------ Observe
        return llm(chunks, t, rule)

    if GREETING.search(text) and "?" not in text and perceived["category"] is not None and not about_delay \
            and len(text.split()) <= 12:
        t = "Greeting or self-introduction with no question; store the facts and greet, no tool needed."
        trace.append(_entry(t, "memory.key_facts", None, dict(session.key_facts)))
        name = session.fact("name", "there")
        city = session.fact("city")
        return llm([{"source": "MEMORY", "kind": "memory", "text": f"Hello {name}" + (f" from {city}" if city else "")
                     + "! How can I help you with your order today?"}], t, "R6")

    t = f"Policy question or {perceived['category']} complaint without an order ID; search the policy handbook."
    p = call(t, search_policy, text)
    top = p["results"][0]
    if top["score"] < MIN_SCORE:
        return llm([], t + f" Top score {top['score']:.3f} < MIN_SCORE {MIN_SCORE}: context insufficient.", "R7")
    chunks = [{"source": h["policy_id"], "kind": "policy", "text": h["text"]} for h in p["results"]
              if h["score"] >= MIN_SCORE]
    return llm(chunks, t, "R7")


# --------------------------------------------------------------------- report
SCRIPT = ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?",
          "Also what is the refund timeline for UPI?", "Can I use two promo codes next time?",
          "How do I change my registered mobile number?", "Do Gold members get free delivery?",
          "The app freezes on the cart page.", "What is the cancellation fee after the restaurant accepts?",
          "Is Cash on Delivery allowed for a 2500 rupee order?",
          "Remind me which order I complained about and what is my name?",
          "What did I ask earlier about changing my number?"]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", {"delay": 104, "inr": 100, "policy": "P01"}),
    ("Order ORD000047 arrived late", {"delay": 58, "inr": 50, "policy": "P01"}),
    ("ORD000009 reached after a long wait", {"delay": 30, "inr": 50, "policy": "P01"}),
    ("ORD000001 was a bit late", {"delay": 29, "inr": 0}),
    ("ORD000002 was fine, just checking the status", {"delay": 8, "inr": 0}),
    ("ORD999999 never reached me", {"tools": ["get_order_details"], "not_found": True}),
    ("Where is ORD00026?", {"tools": []}),
    ("How long does a card refund take?", {"tools": ["search_policy"], "policy": "P02"}),
]


def _check(r: dict, exp: dict) -> tuple[str, str, bool]:
    comp = next((t["observation"] for t in r["trace"] if t["action"] == "check_delay_compensation"), None)
    delay = comp.get("delay_min") if comp else None
    inr = comp.get("compensation_inr") if comp else None
    ok = True
    if "delay" in exp:
        ok &= delay == exp["delay"] and inr == exp["inr"]
    if "policy" in exp:
        ok &= r["answer"].rstrip().endswith(f"[{exp['policy']}]")
    if "tools" in exp:
        ok &= r["tools_called"] == exp["tools"]
    if exp.get("not_found"):
        ok &= "not found" in str(r["trace"][0]["observation"]).lower()
    shown = f"delay {delay}, INR {inr}" if comp else "-"
    return shown, ", ".join(r["tools_called"]) or "none", bool(ok)


def main() -> None:
    import pandas as pd
    md = ["# Agent report (Part E)", "",
          "Generated by `python -m src.agent`. The agent (`src/agent.py`) runs Perceive -> Reason -> Act -> Observe, "
          "uses the tools in `src/tools.py`, the memory in `src/memory.py` and answers through `build_prompt` + "
          "`mock_llm` (`src/llm.py`). Ticket classes come from `classify_ticket` (Part C).", "",
          "## 1. Tools", "",
          "| tool | does | returns |", "|---|---|---|",
          "| `get_order_details(order_id)` | validates `ORD` + 6 digits, looks the order up in `data/processed/orders_clean.csv` | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level, or `{\"error\": ...}` |",
          "| `check_delay_compensation(order_id)` | applies P01 exactly (>= 60 min: INR 100, >= 30 min: INR 50, else INR 0) | order_id, delay_min, compensation_inr, policy_id, or error |",
          "| `predict_refund_risk(order_id)` | builds features with `build_features`, segment lookup, scores `models/model_v2.pkl` | order_id, risk_probability, is_high_risk (>= RISK_THRESHOLD), threshold, model_version, or error |",
          "| `search_policy(query)` | Part D `retrieve`, top 3 | query, results [policy_id, score, text] |", "",
          "## 2. Rule table (Reason stage)", "",
          "Checked in this order; the first matching rule decides. The class label from `classify_ticket` only picks the "
          "policy-question path (and adds `search_policy` for non-delay complaints that carry an order ID). Any "
          "well-formed order ID triggers `get_order_details` and `check_delay_compensation` whatever the class.", "",
          __doc__.split("Rule table", 1)[1].split("\n", 1)[1].strip().rstrip('"').strip(), "",
          "Every answer is produced by `mock_llm` from a prompt that contains: the chosen context chunk first (a P01 "
          "tool result, a policy chunk, or a `[MEMORY]` chunk for memory questions), then the key facts and the two "
          "recalled turns as `[MEMORY]` chunks, and the buffer view in the History section. Validation refusals (R0, R1, "
          "R4b) are written directly, without the LLM and without tools.", ""]

    # 3. validation
    md += ["## 3. Validation behaviour", "", "| case | message | tools called | answer |", "|---|---|---|---|"]
    for name, msg in [("malformed ID", "Where is ORD00026?"), ("empty / whitespace", "   "),
                      ("well-formed but unknown ID", "ORD999999 never reached me")]:
        r = run_agent(msg, Memory())
        md.append(f"| {name} | `{msg!r}` | {', '.join(r['tools_called']) or 'none'} | {r['answer']} |")
    md += ["", "Trace of the unknown-ID case (only one tool call, which returns the not-found error):", "", "```json"]
    import json
    r = run_agent("ORD999999 never reached me", Memory())
    md += [json.dumps(r["trace"], indent=2, default=str), "```", ""]

    # 4-5. scripted session
    mem = Memory()
    rows, results = [], []
    for msg in SCRIPT:
        r = run_agent(msg, mem)
        results.append(r)
        st = r["memory"]
        rows.append({"turn": r["turn"], "user": msg, "answer": r["answer"], "rule": r["rule"],
                     "tools called": ", ".join(r["tools_called"]) or "none",
                     "buffer view tokens": st["view_tokens"], "turns in view / total": f"{st['view_turns']}/{st['buffer_turns']}",
                     "older turns dropped": "yes" if st["dropped_turns"] else "no",
                     "recalled turns (turn: score)": "; ".join(f"{x['turn']}: {x['score']:.3f}" for x in r["recalled"]) or "-"})
        assert st["view_tokens"] <= 150
    tr = pd.DataFrame(rows)
    r3, r11, r12 = results[2], results[10], results[11]
    md += ["## 4. Memory", "",
           "`Memory` keeps (1) a conversation buffer of {role: user|AI, text} for every turn, (2) key facts (name from "
           "\"I am <Name>\" / \"My name is <Name>\", city from \"from <City>\", last order ID), always read with "
           "`.get(key, default)`, and (3) a vector memory: each user turn embedded with all-MiniLM-L6-v2 and stored with "
           "its turn number; `recall(query, k=2)` returns the most similar earlier turns by cosine similarity. "
           "`MAX_CONTEXT_TOKENS = 150` (tokens = whitespace-separated words): `history_for_prompt()` returns only the most "
           "recent turns that fit; older turns leave the buffer view but stay in the vector memory and key facts.", "",
           "## 5. Scripted 12-turn session (one session)", "", tr.to_markdown(index=False), "",
           f"Final key facts: `{mem.key_facts}`.", "",
           "Which memory component answered the key turns:", "",
           f"* **Turn 3** has no order ID. Rule {r3['rule']}: the order ID **{r3['key_facts'].get('last_order_id')}** came from "
           f"the **key facts** (last order ID), and the tools returned the delay and credit: \"{r3['answer']}\"",
           f"* **Turn 11** was answered from the **key facts** after older turns had been dropped from the buffer view "
           f"({r11['memory']['dropped_turns']} of {r11['memory']['buffer_turns']} buffer turns dropped; the turn-1 introduction "
           f"and the turn-2 order are no longer in the view): \"{r11['answer']}\"",
           f"* **Turn 12** was answered from **vector-memory recall**: recalled turn **{r12['recalled'][0]['turn']}** with "
           f"similarity **{r12['recalled'][0]['score']:.3f}** (\"{r12['recalled'][0]['text']}\"): \"{r12['answer']}\"", ""]

    # 6. scenarios
    srows = []
    for i, (msg, exp) in enumerate(SCENARIOS, 1):
        r = run_agent(msg, Memory())
        shown, tools, ok = _check(r, exp)
        srows.append({"#": i, "message": msg, "expected": ", ".join(f"{k}={v}" for k, v in exp.items()),
                      "tools called": tools, "delay / compensation": shown, "answer": r["answer"],
                      "matches": "yes" if ok else "NO"})
    st = pd.DataFrame(srows)
    md += ["## 6. Scenario evaluation (fresh session each)", "", st.to_markdown(index=False), "",
           f"**{(st.matches == 'yes').sum()}/8 scenarios match the expected result.**", ""]

    # 7. single vs multi
    md += ["## 7. Single agent or several", "",
           "I built one agent because every turn is short and needs at most three cheap, deterministic tools over one "
           "order table and one 12-section handbook; a single Reason step with an explicit rule table is easy to test, "
           "trace and explain, and memory lives in one place.",
           "Splitting would add hand-offs, latency and new failure points without improving any answer here.",
           "I would split it when the workload grows: many more tools (payments, restaurant and rider systems), several "
           "languages, or actions with real money that need their own approval step.",
           "Then I would use: (1) a **Triage agent** that validates input, classifies the ticket and extracts the order ID, "
           "handing {text, category, confidence, order_id, customer facts} to the next agent;",
           "(2) an **Order and compensation agent** that calls get_order_details, check_delay_compensation and "
           "predict_refund_risk and hands {order facts, delay, INR credit, risk flag} on;",
           "(3) a **Policy agent** that runs retrieval and returns {policy IDs, quoted text, scores};",
           "(4) a **Response and oversight agent** that writes the reply from those results plus memory, enforces the "
           "80-word and citation rules, and routes high-risk orders (risk >= RISK_THRESHOLD) to a human before any refund "
           "is rejected, as policy P12 requires.", ""]
    with open("docs/agent_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    import json
    with open("data/processed/agent_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"scenarios_passed": int((st.matches == "yes").sum()), "scenarios": len(st)}, f, indent=2)
    print(st[["#", "tools called", "delay / compensation", "matches"]].to_string(index=False))


if __name__ == "__main__":
    main()
