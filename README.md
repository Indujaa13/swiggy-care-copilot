# Swiggy Care Copilot

Predict refund risk, triage care tickets and answer policy questions from the handbook, as one Python repository.

## Overview

The Swiggy Care Copilot is a single working system built in six connected Parts. All data is **synthetic**: it is
produced by `src/generate_data.py` (seed 2604) and imitates a food-delivery care operation; no real customer data is
used. Every number in the reports under `docs/` is pasted from a run of the code in this repository. Money is in INR.

| Part | What it does | Code | Report |
|---|---|---|---|
| A | Audit, clean (4,000 unique orders) and engineer features | `src/data.py`, `src/features.py` | `docs/data_audit.md`, `docs/eda_findings.md` |
| B | K-Means customer segments and a tuned refund-risk model with a cost-based threshold | `src/segments.py`, `src/train.py`, `src/predict.py` | `docs/modelling_report.md`, `models/model_registry.md` |
| C | Ticket cleaning, TF-IDF + logistic regression and MiniLM embeddings + PyTorch classifiers | `src/text.py` | `docs/text_report.md` |
| D | Policy chunking, embeddings, a plain-file vector store, retrieval and a deterministic mock LLM | `src/rag.py`, `src/llm.py`, `prompts/system_prompt.md` | `docs/rag_report.md` |
| E | A tool-using care agent with buffer, key-fact and vector memory | `src/tools.py`, `src/memory.py`, `src/agent.py` | `docs/agent_report.md` |
| F | FastAPI service on localhost, batch vs real-time scoring, model card | `app.py`, `src/predict.py`, `scripts/api_demo.py` | `docs/api_log.md`, this README |

Nothing needs a paid service, an API key or a cloud account. The "LLM" is `mock_llm`, a deterministic Python function.
The only download is the free, keyless `all-MiniLM-L6-v2` embedding model from the public Hugging Face hub, fetched once
and then cached.

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

macOS: run `brew install libomp` before using XGBoost. The first command that needs embeddings (`python -m src.text`)
downloads `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB) into the Hugging Face cache; after that, everything
runs offline (you can set `HF_HUB_OFFLINE=1`).

## How to reproduce

Run from the repository root, in this order (or run `bash scripts/reproduce.sh`, which runs the same commands). The
whole sequence takes about 4 minutes on a laptop CPU.

```bash
python src/generate_data.py      # 1. data/raw/orders.csv, tickets.csv, policies.md
python -m src.data               # 2. data/processed/orders_clean.csv, docs/data_audit.md, docs/eda_findings.md
python -m src.features           # 3. data/processed/orders_features.csv
python -m src.train              # 4. segments (orders_model.csv, customer_segments.csv, models/segmenter.pkl),
                                 #    models/model_v1.pkl, model_v2.pkl, model_registry.md, RISK_THRESHOLD in
                                 #    src/predict.py, docs/modelling_report.md
python -m src.text               # 5. models/ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, ticket_router.json, docs/text_report.md
python -m src.rag                # 6. data/processed/policy_store.jsonl (+ fixed-size store), docs/rag_report.md
python -m src.agent              # 7. docs/agent_report.md
python scripts/api_demo.py       # 8. starts the API, logs real requests -> docs/api_log.md, risk_predictions.csv
python scripts/update_readme.py  # 9. refreshes the results table and model-card numbers in this README
```

Acceptance checks from the brief (clean_orders, features, threshold, predict_one vs predict_batch, clean_text on all
900 tickets, tfidf_manual, classify_ticket, RAG refusals, agent scenarios and API validation):

```bash
python -m pytest -q tests
```

To serve the API yourself (localhost only):

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
# then open the /docs page on that local server for interactive request forms
```

## Repository layout

```text
README.md                  this file (overview, setup, results, model card, monitoring, responsible AI)
requirements.txt           pinned third-party packages
app.py                     Part F FastAPI app: GET /health, POST /predict-risk, /triage, /ask
data/raw/                  generator output, never edited: orders.csv, tickets.csv, policies.md
data/processed/            all derived files (clean orders, features, segments, model table,
                           policy vector stores, batch predictions)
notebooks/                 optional exploration (empty; not graded)
src/generate_data.py       the brief's generator, unchanged
src/data.py                Part A: read_orders, read_tickets, audit_orders, clean_orders, reports
src/features.py            Part A: build_features
src/segments.py            Part B: customer table, K search, K-Means segments
src/train.py               Part B: split, baselines, CV, tuning, threshold, L1/L2, importance, fairness, versioning
src/predict.py             Parts B and F: RISK_THRESHOLD, load_model, predict_one, predict_batch
src/text.py                Part C: clean_text, preprocess, tfidf_manual, embeddings, classifiers, classify_ticket
src/rag.py                 Part D: chunkers, cosine_sim, store, retrieve, keyword baseline, evaluation
src/llm.py                 Part D: build_prompt, mock_llm, answer, MIN_SCORE
src/tools.py               Part E: get_order_details, check_delay_compensation, predict_refund_risk, search_policy
src/memory.py              Part E: Memory (buffer, key facts, vector memory, MAX_CONTEXT_TOKENS guard)
src/agent.py               Part E: run_agent and its rule table
scripts/api_demo.py        Part F: request log and batch vs real-time timing
scripts/reproduce.sh       runs every step above in order
tests/test_acceptance.py   pytest checks of the brief's acceptance criteria
models/                    segmenter.pkl, model_v1.pkl, model_v2.pkl, ticket_tfidf_v1.pkl,
                           ticket_mlp_v1.pt, ticket_router.json, model_registry.md
prompts/system_prompt.md   static part of the prompt (Goal, Constraint, Format, Example)
docs/                      data_audit, eda_findings, modelling_report, text_report, rag_report,
                           agent_report, api_log
```

## Versions used

| item | version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.5.3 |
| pandas | 3.0.5 |
| scikit-learn | 1.10.0 |
| XGBoost | 3.4.1 |
| PyTorch (CPU) | 2.16.0 |
| sentence-transformers / transformers | 6.3.0 / 5.27.1 |
| FastAPI / pydantic / uvicorn | 0.168.3 / 2.14.4 / 0.58.0 |

The brief's reference run used NumPy 2.5.5 and pandas 3.1.1. With the versions above the generator output matches the
brief's table exactly: 4,080 rows x 21 columns, 80 duplicates, 4,000 unique orders, 1,048 customers, 169 / 195 missing
ratings / ages (165 / 189 after removing duplicates), 427 refunds (10.675 %), 900 tickets (150 per class), 12 policies,
and the agent-scenario orders have the quoted times (ORD000266 promised 30, actual 134 minutes).

Note for scikit-learn 1.10: `LogisticRegression` takes `l1_ratio` (0 = L2, 1 = L1) and `alpha = 1/C`; the
L1/L2 comparison therefore uses `solver="saga"` (see `docs/modelling_report.md`, section 7).

## Results summary

The table and the model-card numbers below are written by `python scripts/update_readme.py` from this run's own outputs, so they always match the reports (test set = the 20 % stratified hold-out).

<!-- AUTO:RESULTS:START -->
| Part | metric | value | source |
|---|---|---|---|
| B | champion model | XGBoost (RandomizedSearchCV) (picked by CV average_precision 0.4073) | modelling_report.md §5 |
| B | champion test ROC AUC | 0.7977 | §5 |
| B | champion test precision / recall / F1 at RISK_THRESHOLD = 0.2 | 0.3824 / 0.4588 / 0.4171 | §6 |
| B | test cost at RISK_THRESHOLD = 0.2 (FP INR 15, FN INR 120) | INR 6,465 (vs INR 8,055 at 0.5) | §6 |
| B | always-"no refund" accuracy | 0.8938 | §3 |
| C | Classifier 1 (TF-IDF + logistic regression) macro-F1 | 0.9443 | text_report.md §4 |
| C | Classifier 2 (MiniLM + PyTorch MLP) macro-F1 | 0.9778 | §5 |
| C | classifier used for routing | MiniLM + PyTorch MLP | §6 |
| D | hit@1 / hit@3, semantic retrieval, section chunks | 10/12 (83.3 %) / 11/12 (91.7 %) | rag_report.md §4 |
| D | hit@1 / hit@3, semantic retrieval, 200-character chunks | 10/12 (83.3 %) / 11/12 (91.7 %) | §4 |
| D | hit@1 / hit@3, keyword baseline | 5/12 (41.7 %) / 6/12 (50.0 %) | §4 |
| D | answers with the correct policy ID / out-of-scope refused (MIN_SCORE = 0.2) | 10/12 / 3/3 | §6 |
| E | scenario checks passed | 8/8 | agent_report.md §6 |
<!-- AUTO:RESULTS:END -->

## Model card

<!-- AUTO:MODEL_CARD:START -->
**Model.** `models/model_v2.pkl`: XGBoost (RandomizedSearchCV) (n_estimators=108, max_depth=2, learning_rate=0.0414, subsample=0.6795, colsample_bytree=0.6481, min_child_weight=7, reg_lambda=3.9751), predicting `refund_requested` for a
delivered order, with decision threshold `RISK_THRESHOLD = 0.2`. Baseline `model_v1.pkl` is the best untuned model by
CV ROC AUC (Logistic regression). Registry: `models/model_registry.md`.

**Intended use.** Rank delivered orders by refund risk so the care team can check the riskiest ones proactively (for
example an apology or a goodwill credit), and give the care agent a risk signal. It is a decision-support tool; it must
not be used to reject a refund or penalise a customer automatically.

**Data.** Synthetic orders from `src/generate_data.py` (4,000 unique orders from 1,048 customers, January to June
2026, 10.675 % refunds). Training uses an 80 % stratified split (3,200 orders); evaluation uses the 800-order hold-out.
Features: delivery delay, ratings, order and customer attributes, date features, one-hot city tier / cuisine / payment /
weather, membership level and K-Means segment (see `docs/data_audit.md`).

**Metrics (test set).** ROC AUC 0.7977; at the 0.2 threshold precision 0.3824, recall
0.4588, F1 0.4171 (39 of 85 refunds caught, 63 false alarms). The threshold was
chosen on the test set with a cost model, so the cost estimate is optimistic.

**Fairness (Part B §8).** Metro vs Tier-2 at the 0.2 threshold: share flagged 0.1104 vs
0.1928 (gap 0.0824), recall 0.4328 vs 0.5556 (gap 0.1227),
precision 0.4143 vs 0.3125 (gap 0.1018). Tier-2 orders are genuinely delayed more often,
which explains a higher flag rate; the gaps are indicative only, because Tier-2 has 166 test orders and
only 18 positives.

**Known limitations.** Synthetic data with a known generating process, so real-world performance will differ. Modest
discrimination (ROC AUC about 0.80) and low precision at the chosen threshold. Delay is only
known after delivery, so the model scores delivered orders, not orders in flight. Cleaning statistics and segments are
computed on all rows (a stated simplification). The threshold was chosen on the test set. The tuned random forest and
XGBoost score almost the same in cross-validation, so the champion can differ between operating systems (floating-point
differences in XGBoost); this README is regenerated from each run so it always matches the reports.

**Human-oversight rule.** Any order flagged high risk (probability >= 0.2) is reviewed by a care executive before any
automatic refund rejection or account action, as policy P12 requires. Compensation amounts come only from the
deterministic P01 rule in `check_delay_compensation`, never from the model, and the agent refuses (instead of
guessing) when no policy matches.
<!-- AUTO:MODEL_CARD:END -->

## Monitoring and retraining

| signal | how it is measured | retraining / review trigger |
|---|---|---|
| Refund rate | weekly share of orders with `refund_requested = 1` | moves more than 2 percentage points from the 10.7 % training rate for two weeks in a row |
| Delivery delay distribution | weekly mean and 90th percentile of `delay_min`; population stability index (PSI) against training | PSI > 0.2, or mean delay shifts by more than 5 minutes |
| Model quality on labelled weeks | ROC AUC and recall at RISK_THRESHOLD on orders whose refund outcome is known | ROC AUC below 0.75 or recall below 0.35 for a month |
| Ticket category mix | weekly share of each of the six classes from `/triage` | any class share changes by more than 10 points, or a new complaint type appears |
| Triage confidence | share of tickets classified with confidence below 0.6 | above 15 % of weekly tickets: relabel a sample and retrain the classifier |
| Retrieval refusals | share of `/ask` questions answered "No policy found" | above 20 %: review the handbook and the MIN_SCORE |
| Fairness gap | Metro vs Tier-2 recall gap at the threshold, monthly | gap above 0.10 on at least 50 positives per group |

A policy change (for example new delay limits) does not need retraining: edit the handbook and rebuild the store with
`python -m src.rag`; only `check_delay_compensation`'s P01 table must be updated with it.

## Versioning

* **Git** holds code (`src/`, `app.py`, `scripts/`), the prompt, the reports, `requirements.txt` and the small raw
  synthetic files that the brief asks to commit. Git is good at line-based diffs of text.
* **A data-and-model version control system such as DVC** should hold the larger, binary or frequently regenerated
  artefacts: `data/processed/*` (feature tables, vector stores, batch predictions), `models/*.pkl` and `*.pt`, and in a
  real deployment the raw order and ticket extracts. DVC stores them in remote storage and commits only small pointer
  files with content hashes to Git, so each Git commit names the exact data and model versions it used. (In this
  assignment they are committed to Git directly because they are small and the grader needs them.)
* **Why code alone cannot reproduce a model:** a trained model is a function of the code *and* the exact training data
  (and library versions). If the data changes (new orders, a different extract, a fix in the generator, or a library
  release that changes random draws) the same code with `random_state=42` produces a different split, different
  segments and different trees. Reproducing `model_v2.pkl` needs the data version it was trained on, which is why data
  and model are versioned together.

## Responsible AI checklist

| item | status | where it is shown |
|---|---|---|
| Data representativeness | **not met** (stated) | Data is synthetic and only 10 cities; Tier-2 has 817 of 4,000 orders. `docs/eda_findings.md` (d) shows group sizes. A real deployment must check coverage against live traffic. |
| Missing data and outliers handled | met | `docs/data_audit.md`: duplicates removed, medians for missing rating and age with reasons, 410 high-value orders flagged with `is_high_value_order` instead of deleted |
| Bias evaluated on all groups | met (for city tier) | `docs/modelling_report.md` §8: demographic parity, recall and precision for Metro and Tier-2, with sample sizes; other attributes (age, payment mode) are not yet evaluated |
| Stability under cross-validation | met | `docs/modelling_report.md` §4-5: 5-fold stratified CV means and standard deviations of ROC AUC for every model |
| Explainability | met | `docs/modelling_report.md` §7: L1/L2 coefficients, impurity and permutation importance; every agent answer cites its policy ID or [MEMORY]; agent trace in `docs/agent_report.md` |
| Privacy | met | Synthetic data only; customers are pseudonymous IDs; no keys, tokens or passwords in the repository; the API runs on localhost and keeps session memory in process only |
| Human oversight for high-risk decisions | met | Model card above and `docs/agent_report.md` §7: high-risk orders go to a human before any rejection (P12); compensation uses a fixed rule, not the model |
| Continuous monitoring | met (as a plan) | "Monitoring and retraining" section above: seven signals with concrete triggers |
