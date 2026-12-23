# Model registry

Written by `python -m src.train`. Load with `src.predict.load_model("v1")` or `load_model("v2")`. Version in production: **v2**, decision threshold RISK_THRESHOLD = 0.2.

| version   | file                | training data                                      | model type                                                | key hyperparameters                                                                                                                   |   test ROC AUC |   test F1 (thr 0.5) |   test F1 (thr 0.2) | date       |
|:----------|:--------------------|:---------------------------------------------------|:----------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------|---------------:|--------------------:|--------------------:|:-----------|
| v1        | models/model_v1.pkl | data/processed/orders_model.csv (80 % train split) | Logistic regression (best untuned baseline by CV ROC AUC) | alpha=1.0, l1_ratio=0.0, solver=auto, max_iter=2000                                                                                   |         0.7896 |              0.3429 |              0.3911 | 2026-12-22 |
| v2        | models/model_v2.pkl | data/processed/orders_model.csv (80 % train split) | XGBoost (RandomizedSearchCV) (champion)                   | n_estimators=108, max_depth=2, learning_rate=0.0414, subsample=0.6795, colsample_bytree=0.6481, min_child_weight=7, reg_lambda=3.9751 |         0.7977 |              0.3462 |              0.4171 | 2026-12-22 |

Other artefacts: `models/segmenter.pkl` (scaler + K-Means, K=3), `models/ticket_tfidf_v1.pkl` and `models/ticket_mlp_v1.pt` (Part C ticket classifiers).
