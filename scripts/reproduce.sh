#!/usr/bin/env bash
# Regenerate every data file, model and report, in order. Run from the repository root.
set -euo pipefail
python src/generate_data.py      # data/raw/*            (Part A)
python -m src.data               # orders_clean.csv, docs/data_audit.md, docs/eda_findings.md
python -m src.features           # orders_features.csv
python -m src.train              # segments + models + docs/modelling_report.md (Part B)
python -m src.text               # ticket classifiers + docs/text_report.md       (Part C)
python -m src.rag                # policy stores + docs/rag_report.md             (Part D)
python -m src.agent              # docs/agent_report.md                            (Part E)
python scripts/api_demo.py       # docs/api_log.md, risk_predictions.csv          (Part F)
python scripts/update_readme.py  # README results + model card numbers
