"""Rewrite the auto-generated blocks of README.md (results table and model-card numbers) from this
run's own outputs, so the README always matches the reports even if a platform picks a different
champion. Run from the repository root after the other steps:  python scripts/update_readme.py
"""
from __future__ import annotations

import json
import re


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    m = load("models/metrics_summary.json")
    t = load("models/ticket_router.json")
    r = load("data/processed/rag_metrics.json")
    a = load("data/processed/agent_metrics.json")
    h = r["hits"]
    pct = lambda n: f"{n}/12 ({n / 12 * 100:.1f} %)"
    chosen = "MiniLM + PyTorch MLP" if t["chosen"] == "mlp" else "TF-IDF + logistic regression"
    thr = m["risk_threshold"]
    fm, f2, g = m["fairness"]["Metro"], m["fairness"]["Tier-2"], m["fairness_gaps"]

    results = f"""| Part | metric | value | source |
|---|---|---|---|
| B | champion model | {m['champion']} (picked by CV {m['tuning_metric']} {m['champion_cv_score']}) | modelling_report.md §5 |
| B | champion test ROC AUC | {m['champion_test_roc_auc']} | §5 |
| B | champion test precision / recall / F1 at RISK_THRESHOLD = {thr} | {m['precision']} / {m['recall']} / {m['f1']} | §6 |
| B | test cost at RISK_THRESHOLD = {thr} (FP INR 15, FN INR 120) | INR {m['cost_at_threshold']:,} (vs INR {m['cost_at_0_5']:,} at 0.5) | §6 |
| B | always-"no refund" accuracy | {m['always_no_accuracy']} | §3 |
| C | Classifier 1 (TF-IDF + logistic regression) macro-F1 | {t['macro_f1_tfidf']} | text_report.md §4 |
| C | Classifier 2 (MiniLM + PyTorch MLP) macro-F1 | {t['macro_f1_mlp']} | §5 |
| C | classifier used for routing | {chosen} | §6 |
| D | hit@1 / hit@3, semantic retrieval, section chunks | {pct(h['semantic (section)']['hit@1'])} / {pct(h['semantic (section)']['hit@3'])} | rag_report.md §4 |
| D | hit@1 / hit@3, semantic retrieval, 200-character chunks | {pct(h['semantic (fixed 200)']['hit@1'])} / {pct(h['semantic (fixed 200)']['hit@3'])} | §4 |
| D | hit@1 / hit@3, keyword baseline | {pct(h['keyword (section)']['hit@1'])} / {pct(h['keyword (section)']['hit@3'])} | §4 |
| D | answers with the correct policy ID / out-of-scope refused (MIN_SCORE = {r['min_score']}) | {r['correct_policy']}/12 / {r['out_of_scope_refused']}/3 | §6 |
| E | scenario checks passed | {a['scenarios_passed']}/{a['scenarios']} | agent_report.md §6 |"""

    card = f"""**Model.** `models/model_v2.pkl`: {m['champion']} ({m['champion_params']}), predicting `refund_requested` for a
delivered order, with decision threshold `RISK_THRESHOLD = {thr}`. Baseline `model_v1.pkl` is the best untuned model by
CV ROC AUC ({m['baseline_v1']}). Registry: `models/model_registry.md`.

**Intended use.** Rank delivered orders by refund risk so the care team can check the riskiest ones proactively (for
example an apology or a goodwill credit), and give the care agent a risk signal. It is a decision-support tool; it must
not be used to reject a refund or penalise a customer automatically.

**Data.** Synthetic orders from `src/generate_data.py` (4,000 unique orders from 1,048 customers, January to June
2026, 10.675 % refunds). Training uses an 80 % stratified split (3,200 orders); evaluation uses the 800-order hold-out.
Features: delivery delay, ratings, order and customer attributes, date features, one-hot city tier / cuisine / payment /
weather, membership level and K-Means segment (see `docs/data_audit.md`).

**Metrics (test set).** ROC AUC {m['champion_test_roc_auc']}; at the {thr} threshold precision {m['precision']}, recall
{m['recall']}, F1 {m['f1']} ({m['tp']} of {m['test_positives']} refunds caught, {m['fp']} false alarms). The threshold was
chosen on the test set with a cost model, so the cost estimate is optimistic.

**Fairness (Part B §8).** Metro vs Tier-2 at the {thr} threshold: share flagged {fm['predicted_risky_share']} vs
{f2['predicted_risky_share']} (gap {g['predicted_risky_share']}), recall {fm['recall']} vs {f2['recall']} (gap {g['recall']}),
precision {fm['precision']} vs {f2['precision']} (gap {g['precision']}). Tier-2 orders are genuinely delayed more often,
which explains a higher flag rate; the gaps are indicative only, because Tier-2 has {int(f2['test_orders'])} test orders and
only {int(f2['positives'])} positives.

**Known limitations.** Synthetic data with a known generating process, so real-world performance will differ. Modest
discrimination (ROC AUC about {m['champion_test_roc_auc']:.2f}) and low precision at the chosen threshold. Delay is only
known after delivery, so the model scores delivered orders, not orders in flight. Cleaning statistics and segments are
computed on all rows (a stated simplification). The threshold was chosen on the test set. The tuned random forest and
XGBoost score almost the same in cross-validation, so the champion can differ between operating systems (floating-point
differences in XGBoost); this README is regenerated from each run so it always matches the reports.

**Human-oversight rule.** Any order flagged high risk (probability >= {thr}) is reviewed by a care executive before any
automatic refund rejection or account action, as policy P12 requires. Compensation amounts come only from the
deterministic P01 rule in `check_delay_compensation`, never from the model, and the agent refuses (instead of
guessing) when no policy matches."""

    text = open("README.md", encoding="utf-8").read()
    for name, block in [("RESULTS", results), ("MODEL_CARD", card)]:
        pat = re.compile(rf"(<!-- AUTO:{name}:START -->).*?(<!-- AUTO:{name}:END -->)", re.S)
        assert pat.search(text), f"marker {name} missing"
        text = pat.sub(lambda mm: mm.group(1) + "\n" + block + "\n" + mm.group(2), text)
    open("README.md", "w", encoding="utf-8").write(text)
    print("README.md updated:", m["champion"], "threshold", thr)


if __name__ == "__main__":
    main()
