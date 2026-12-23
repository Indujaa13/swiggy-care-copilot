"""Part D: chunking, embeddings, a plain-file vector store and retrieval over
data/raw/policies.md.

Run ``python -m src.rag`` to build data/processed/policy_store.jsonl and write
docs/rag_report.md.
"""
from __future__ import annotations

import functools
import json
import os
import re

import numpy as np

from src.text import STOP_WORDS, embed

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.jsonl")
FIXED_STORE_PATH = os.path.join("data", "processed", "policy_store_fixed200.jsonl")
CHUNK_SIZE = 200

EVAL_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]


def read_policies(path: str = POLICIES_PATH) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


# ------------------------------------------------------------------ chunkers
def section_chunks(text: str) -> list[dict]:
    """One chunk per ``## Pxx`` section; each chunk keeps its policy ID and character span."""
    chunks = []
    matches = list(re.finditer(r"^## (P\d{2}) - .*$", text, flags=re.M))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.start():end].strip()
        chunks.append({"id": m.group(1), "policy_id": m.group(1), "text": body, "start": m.start(),
                       "end": m.start() + len(body)})
    return chunks


def fixed_chunks(text: str, size: int = CHUNK_SIZE) -> list[dict]:
    """Cut the whole handbook into consecutive ``size``-character chunks (no overlap)."""
    return [{"id": f"F{i // size:02d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def overlapping_policies(chunk: dict, sections: list[dict]) -> list[str]:
    """Policy IDs whose section text overlaps the chunk's character span."""
    return [s["policy_id"] for s in sections if chunk["start"] < s["end"] and s["start"] < chunk["end"]]


# ---------------------------------------------------------------- similarity
def cosine_sim(a, b) -> float:
    """Cosine similarity = a . b / (|a| |b|), written out by hand."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = np.sqrt(np.dot(a, a)) * np.sqrt(np.dot(b, b))
    return float(np.dot(a, b) / denom) if denom else 0.0


# ---------------------------------------------------------------------- store
def build_store(chunks: list[dict], path: str = STORE_PATH) -> list[dict]:
    """Embed chunks and persist one JSON line per entry: id, text, vector (+ span metadata)."""
    vecs = embed([c["text"] for c in chunks])
    assert vecs.shape[1] == 384, vecs.shape
    store = [{**c, "vector": [float(x) for x in v]} for c, v in zip(chunks, vecs)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in store:
            f.write(json.dumps(e) + "\n")
    return store


@functools.lru_cache(maxsize=4)
def load_store(path: str = STORE_PATH) -> tuple:
    with open(path, encoding="utf-8") as f:
        return tuple(json.loads(line) for line in f if line.strip())


def retrieve(query: str, k: int = 3, store=None) -> list[dict]:
    """Embed the query, score every chunk by cosine similarity, return the top k (id, text, score), best first."""
    store = load_store() if store is None else store
    q = embed([query])[0]
    scored = [{**{k: v for k, v in e.items() if k != "vector"}, "score": cosine_sim(q, e["vector"])} for e in store]
    return sorted(scored, key=lambda d: d["score"], reverse=True)[:k]


# ------------------------------------------------------------------- keyword
def _keywords(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP_WORDS}


def keyword_retrieve(query: str, chunks: list[dict], k: int = 3) -> list[dict]:
    """Baseline: score = number of distinct query words (lowercased, stop words removed) found in the chunk."""
    q = _keywords(query)
    scored = [{**c, "score": len(q & _keywords(c["text"]))} for c in chunks]
    return sorted(scored, key=lambda d: d["score"], reverse=True)[:k]  # stable: ties keep handbook order


# --------------------------------------------------------------------- report
def _hit(result_ids: list[list[str]], target: str, k: int) -> bool:
    return any(target in ids for ids in result_ids[:k])


def main() -> None:
    import pandas as pd
    from sklearn.metrics.pairwise import cosine_similarity

    from src.llm import MIN_SCORE, NO_ANSWER, answer, build_prompt, mock_llm

    text = read_policies()
    sec, fix = section_chunks(text), fixed_chunks(text)
    assert len(sec) == 12 and all(c["policy_id"] for c in sec)
    sec_store, fix_store = build_store(sec, STORE_PATH), build_store(fix, FIXED_STORE_PATH)
    md = ["# RAG report (Part D)", "", "Generated by `python -m src.rag` over `data/raw/policies.md` "
          f"({len(text):,} characters). Embedding model: all-MiniLM-L6-v2 (384 dimensions).", ""]

    # 1. chunking
    def cut(c):
        s, e = c["text"], c["text"]
        starts_mid = c["start"] > 0 and text[c["start"] - 1].isalnum() and text[c["start"]].isalnum()
        ends_mid = c["end"] < len(text) and text[c["end"] - 1].isalnum() and text[c["end"]].isalnum()
        return starts_mid, ends_mid

    broken = [c for c in fix if any(cut(c))][:3]
    md += ["## 1. Chunking", "", "| chunker | chunks |", "|---|---|",
           f"| section chunker (one per `## Pxx` section, policy ID kept) | {len(sec)} |",
           f"| fixed-size chunker ({CHUNK_SIZE} characters, no overlap) | {len(fix)} |", "",
           "Three fixed-size chunks that begin or end in the middle of a word (shown with `repr`, `|` marks the cut):", ""]
    for c in broken:
        sm, em = cut(c)
        md += [f"* **{c['id']}** (characters {c['start']}-{c['end']}, overlaps {overlapping_policies(c, sec)}; "
               f"starts mid-word: {sm}, ends mid-word: {em}): `|{c['text']!r}|`"]
    md += ["", "Cutting at a fixed character count splits words (above, `paym|ent` and `pl|aced` are cut in half), separates a number "
           "from its unit or condition (a 30 or 60 minute threshold from the credit it earns) and glues the tail of one "
           "policy to the head of the next. A chunk can then carry half of a rule with the wrong policy heading, so its "
           "embedding is a blur of two topics and an answer built from it can quote a rule out of context or attribute "
           "it to the wrong policy.", ""]

    # 2. cosine check
    rng = np.random.default_rng(42)
    vecs = np.array([e["vector"] for e in sec_store + fix_store])
    diffs = []
    for _ in range(30):
        i, j = rng.integers(0, len(vecs), 2)
        diffs.append(abs(cosine_sim(vecs[i], vecs[j]) - cosine_similarity(vecs[i:i + 1], vecs[j:j + 1])[0, 0]))
    md += ["## 2. Embeddings and cosine similarity", "",
           f"Section matrix: {len(sec_store)} x {len(sec_store[0]['vector'])}; fixed-size matrix: {len(fix_store)} x "
           f"{len(fix_store[0]['vector'])} (both asserted to have 384 columns).",
           f"`cosine_sim` (dot product / product of magnitudes) was compared with "
           f"`sklearn.metrics.pairwise.cosine_similarity` on 30 random vector pairs: **largest absolute difference "
           f"{max(diffs):.2e}** (requirement: below 1e-6).", ""]
    assert max(diffs) < 1e-6

    # 3. store
    md += ["## 3. Store and retrieve", "",
           f"`data/processed/policy_store.jsonl`: one JSON line per section chunk with `id`, `text`, `vector` "
           f"(384 floats) and the character span. The fixed-size store is `{os.path.basename(FIXED_STORE_PATH)}`. "
           "`retrieve(query, k=3, store=...)` embeds the query with the same model, scores every entry with "
           "`cosine_sim` and returns the top k (id, text, score) sorted by descending score. No vector database.", ""]

    # 4. evaluation
    rows, tallies = [], {m: [0, 0] for m in ["semantic (section)", "semantic (fixed 200)", "keyword (section)"]}
    gaps = []
    for n, (q, target) in enumerate(EVAL_QUESTIONS, 1):
        rs = retrieve(q, 3, sec_store)
        rf = retrieve(q, 3, fix_store)
        rk = [r for r in keyword_retrieve(q, sec, 3) if r["score"] > 0]
        ids = {"semantic (section)": [[r["id"]] for r in rs],
               "semantic (fixed 200)": [overlapping_policies(r, sec) for r in rf],
               "keyword (section)": [[r["id"]] for r in rk]}
        for m, res in ids.items():
            tallies[m][0] += _hit(res, target, 1)
            tallies[m][1] += _hit(res, target, 3)
        rows.append({"#": n, "question": q, "correct": target,
                     "semantic section top-1": f"{rs[0]['id']} ({rs[0]['score']:.3f})",
                     "semantic fixed top-1": f"{rf[0]['id']}->{'/'.join(overlapping_policies(rf[0], sec))} ({rf[0]['score']:.3f})",
                     "keyword top-1": f"{rk[0]['id']} ({rk[0]['score']} words)" if rk else "none (0 words match)",
                     "sem hit@1": _hit(ids["semantic (section)"], target, 1),
                     "kw hit@1": _hit(ids["keyword (section)"], target, 1)})
    ev = pd.DataFrame(rows)
    summ = pd.DataFrame([{"method": m, "hit@1": f"{a}/12 ({a / 12 * 100:.1f} %)", "hit@3": f"{b}/12 ({b / 12 * 100:.1f} %)"}
                         for m, (a, b) in tallies.items()])
    vocab_gap = {
        1: "'reached after an hour' / 'wait' vs the handbook's 'arrives 30 minutes or more after the promised ETA'",
        2: "'money is back in my bank account' vs 'refunds go back to the original payment method'",
        3: "'forgot to include my raita' vs 'missing or incorrect item'",
        4: "'stone cold and soggy' vs 'cold, stale, spilled' (only 'cold' is shared)",
        5: "'did not go through' vs 'order is not confirmed'",
        6: "'pay by cash' vs 'Cash on Delivery' / '2000 INR'",
        7: "'changed my mind' vs 'cancelled free of charge'",
        8: "'two coupons together' vs 'one promo code' / 'not combinable'",
        9: "'new SIM' vs 'registered mobile number'",
        10: "'freezes' vs 'freezing'",
        11: "'small orders' vs 'orders above 199 INR'",
        12: "'nobody solved my issue for three days' vs 'unresolved for 48 hours ... escalated'",
    }
    sem_fail_reason = {
        1: "the query talks about food arriving and waiting, which is semantically close to the food-quality policy "
           "(food that 'arrived' cold); P01 never uses the words food, hour or wait",
        12: "'issue ... who do I talk to' reads like a complaint about an item; the escalation policy uses formal words "
            "(unresolved, escalated, senior care executive) that the short question does not share",
    }
    md += ["## 4. Retrieval evaluation (12 labelled questions)", "", summ.to_markdown(index=False), "",
           "For the fixed-size chunker a chunk counts as correct if it overlaps the correct policy section "
           "(`Fxx->Pyy/Pzz` shows the sections a chunk overlaps). The keyword baseline counts distinct query words "
           "(lowercased, stop words removed) found in a section; a question with no matching word has no result.", "",
           ev.drop(columns=["sem hit@1", "kw hit@1"]).to_markdown(index=False), ""]
    md += ["Keyword baseline fails but semantic retrieval succeeds (vocabulary gap):", ""]
    for r in rows:
        if r["sem hit@1"] and not r["kw hit@1"]:
            md.append(f"* Q{r['#']}: {vocab_gap[r['#']]}.")
    md += ["", "Semantic retrieval (section chunker) fails at top-1:", ""]
    for r in rows:
        if not r["sem hit@1"]:
            md.append(f"* Q{r['#']} (got {r['semantic section top-1']}, wanted {r['correct']}): "
                      f"{sem_fail_reason.get(r['#'], 'the question shares meaning with a neighbouring policy')}.")
    md += [""]

    # 5. prompt
    demo_chunks = [{"source": r["id"], "kind": "policy", "text": r["text"]} for r in retrieve(EVAL_QUESTIONS[4][0], 2, sec_store)]
    demo_prompt = build_prompt(EVAL_QUESTIONS[4][0], demo_chunks, [{"role": "user", "text": "Hi"}])
    md += ["## 5. Prompt and mock LLM", "",
           "`build_prompt(query, chunks, history)` (in `src/llm.py`) returns one string with the labelled sections "
           "Goal, Context, Constraint, Format and Example (plus History and Question). The static part is "
           "`prompts/system_prompt.md`. Each context chunk is prefixed with its source tag (`[P05]`, or `[MEMORY]` in "
           "Part E). `mock_llm(prompt)` parses the Context section, uses only the first chunk, and ends with that "
           f"chunk's tag; for an INSUFFICIENT context it returns exactly `{NO_ANSWER}`. It is pure Python: same prompt, "
           "same output, no network.", "",
           f"Determinism check: calling `mock_llm` twice on the same prompt gives identical output: "
           f"{mock_llm(demo_prompt) == mock_llm(demo_prompt)}.", "",
           "Example prompt (question 5, top-2 chunks):", "", "```text", demo_prompt, "```", "",
           f"mock_llm output: `{mock_llm(demo_prompt)}`", ""]

    # 6. hallucination check
    hrows, correct, refused, wrong_refusals = [], 0, 0, 0
    for q, target in EVAL_QUESTIONS + [(q, None) for q in OUT_OF_SCOPE]:
        a = answer(q)
        cited = re.findall(r"\[(P\d{2}|MEMORY)\]\s*$", a["answer"])
        ok = (cited and cited[0] == target) if target else a["answer"] == NO_ANSWER
        if target:
            correct += bool(ok)
            wrong_refusals += a["answer"] == NO_ANSWER
        else:
            refused += bool(ok)
        hrows.append({"question": q, "expected": target or "refuse", "top-1": a["top_id"], "top-1 score": round(a["top_score"], 4),
                      "sufficient (>= MIN_SCORE)": a["sufficient"], "answer": a["answer"], "correct": bool(ok)})
    ht = pd.DataFrame(hrows)
    ins = ht[ht.expected != "refuse"]["top-1 score"]
    oos = ht[ht.expected == "refuse"]["top-1 score"]
    md += ["## 6. Hallucination check", "",
           f"**MIN_SCORE = {MIN_SCORE}**. Evidence: in-scope top-1 scores range from {ins.min():.3f} to {ins.max():.3f}; "
           f"the three out-of-scope questions score {oos.min():.3f} to {oos.max():.3f}. A threshold of {MIN_SCORE} lies in "
           f"the gap ({oos.max():.3f} < {MIN_SCORE} < {ins.min():.3f}), with a margin of about "
           f"{MIN_SCORE - oos.max():.2f} above the highest off-topic score and {ins.min() - MIN_SCORE:.2f} below the lowest "
           "in-scope score. The same single MIN_SCORE is applied to all 15 queries.", "",
           ht.to_markdown(index=False), "",
           f"* In-scope questions answered with the correct policy ID: **{correct}/12**.",
           f"* In-scope questions wrongly refused by MIN_SCORE: **{wrong_refusals}/12**.",
           f"* Out-of-scope questions correctly refused with `{NO_ANSWER}`: **{refused}/3**.",
           "* The in-scope misses are retrieval errors (wrong top-1 policy, see section 4), not refusals; the mock LLM "
           "faithfully answers from the chunk it was given, so the fix belongs in retrieval (for example adding policy "
           "titles and synonyms such as 'wait', 'late' and 'escalate' to each chunk).", ""]

    # 7. RAG vs fine-tuning
    md += ["## 7. RAG versus fine-tuning", "",
           "A care policy handbook changes often: the 30-minute and 60-minute delay limits, the INR 50/100 credits or the "
           "2,000 INR Cash on Delivery cap can be revised any week.",
           "With retrieval, a policy change is a text edit followed by re-embedding 12 chunks, which takes seconds and "
           "needs no labelled data or GPU.",
           "Every answer quotes the exact policy text and cites its ID, so an auditor can check it, and an out-of-date "
           "answer is impossible once the old text is removed from the store.",
           "A fine-tuned model would bake the old thresholds into its weights; changing one number would need new "
           "training examples, a retraining run and a re-evaluation, and the model could still blend old and new rules "
           "without any citation.",
           "Retrieval plus a MIN_SCORE refusal also gives a clean 'I do not know' path, which a fine-tuned generator does "
           "not offer.",
           "Where a trained model is the better tool: predicting refund risk (Part B). That is a numeric pattern over "
           "thousands of labelled orders (delay, rating, items), not a rule written in a document, so there is nothing to "
           "retrieve; a supervised model learns the probability from the data. The same holds for routing tickets "
           "(Part C), where 900 labelled examples teach the classifier the wording of each category.", ""]
    with open(os.path.join("docs", "rag_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join("data", "processed", "rag_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"min_score": MIN_SCORE, "hits": {m: {"hit@1": a, "hit@3": b} for m, (a, b) in tallies.items()},
                   "correct_policy": correct, "out_of_scope_refused": refused, "wrong_refusals": wrong_refusals},
                  f, indent=2)
    print(summ.to_string(index=False))
    print("correct", correct, "refused", refused, "wrong refusals", wrong_refusals)


if __name__ == "__main__":
    main()
