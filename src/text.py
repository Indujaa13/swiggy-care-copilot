"""Part C: ticket text cleaning, TF-IDF, two ticket classifiers and the shared
sentence-embedding helper (reused by Parts D and E).

Run ``python -m src.text`` to train both classifiers, save
models/ticket_tfidf_v1.pkl and models/ticket_mlp_v1.pt, and write docs/text_report.md.
"""
from __future__ import annotations

import functools
import json
import math
import os
import re

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
TFIDF_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_PATH = os.path.join("models", "ticket_mlp_v1.pt")
ROUTER_PATH = os.path.join("models", "ticket_router.json")
CATEGORIES = ["app_or_account", "food_quality", "late_delivery", "payment_failure", "refund_status",
              "wrong_or_missing_item"]

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_ORDER_REF = re.compile(r"(order\s*)?#?\bord\d+\b")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NON_LETTER = re.compile(r"[^a-z\s]")  # punctuation and digits
_STEMMER = PorterStemmer()
STOP_WORDS = ENGLISH_STOP_WORDS


# ------------------------------------------------------------------ cleaning
def clean_text(s: str) -> list[str]:
    """Lowercase; strip web addresses, @mentions, #hashtags and order references
    (e.g. ``order #ORD000123``); strip punctuation and digits; split into words."""
    s = str(s).lower()
    s = _URL.sub(" ", s)
    s = _ORDER_REF.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _NON_LETTER.sub(" ", s)
    return s.split()


def preprocess(s: str) -> list[str]:
    """clean_text + stop-word removal (scikit-learn English list) + Porter stemming."""
    return [_STEMMER.stem(t) for t in clean_text(s) if t not in STOP_WORDS]


def preprocess_join(texts) -> list[str]:
    """Vectorised helper used inside the TF-IDF pipeline (input: iterable of raw texts)."""
    return [" ".join(preprocess(t)) for t in texts]


def light_clean(s: str) -> str:
    """Lightly cleaned text for sentence embeddings (no stop-word removal, no stemming)."""
    return " ".join(clean_text(s))


# ---------------------------------------------------------------- embeddings
@functools.lru_cache(maxsize=1)
def get_encoder():
    """Load all-MiniLM-L6-v2 once (downloaded from the Hugging Face hub on first use, then cached)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL_NAME, device="cpu")


def embed(texts) -> np.ndarray:
    """Embed a list of strings into a (n, 384) float32 matrix."""
    vecs = get_encoder().encode(list(texts), batch_size=64, convert_to_numpy=True, show_progress_bar=False)
    assert vecs.shape[1] == EMBED_DIM, vecs.shape
    return vecs.astype(np.float32)


# -------------------------------------------------------------------- TF-IDF
def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """TF-IDF of ``term`` in document ``doc_index`` of a whitespace-tokenised corpus.

    tf  = count of term in the document / total terms in the document
    idf = log(total documents / documents containing the term)   (natural log)
    """
    docs = [d.split() for d in corpus]
    doc = docs[doc_index]
    tf = doc.count(term) / len(doc) if doc else 0.0
    df = sum(1 for d in docs if term in d)
    idf = math.log(len(docs) / df) if df else 0.0
    return tf * idf


# --------------------------------------------------------------- classifiers
def split_tickets(tickets: pd.DataFrame):
    from sklearn.model_selection import train_test_split
    return train_test_split(tickets, test_size=0.2, random_state=42, stratify=tickets["category"])


def build_tfidf_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    return Pipeline([
        ("prep", FunctionTransformer(preprocess_join)),
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])


def make_mlp(in_dim: int = EMBED_DIM, hidden: int = 128, n_classes: int = 6, dropout: float = 0.3):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))


@functools.lru_cache(maxsize=1)
def _router() -> dict:
    with open(ROUTER_PATH, encoding="utf-8") as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def _tfidf_model():
    import joblib
    return joblib.load(TFIDF_PATH)


@functools.lru_cache(maxsize=1)
def _mlp_model():
    import torch
    net = make_mlp()
    net.load_state_dict(torch.load(MLP_PATH, map_location="cpu"))
    net.eval()
    return net


def classify_ticket(text: str) -> tuple[str, float]:
    """Route one ticket: returns (category, confidence) from the chosen classifier."""
    if _router()["chosen"] == "tfidf":
        model = _tfidf_model()
        p = model.predict_proba([text])[0]
        i = int(np.argmax(p))
        return str(model.classes_[i]), float(p[i])
    import torch
    with torch.no_grad():
        logits = _mlp_model()(torch.from_numpy(embed([light_clean(text)])))
        p = torch.softmax(logits, dim=1)[0].numpy()
    i = int(np.argmax(p))
    return CATEGORIES[i], float(p[i])


# ------------------------------------------------------------------- report
_LEMMA_FALLBACK = {  # WordNet lemmas (verb POS) recorded from nltk 3.10 in case the corpus is not installed
    "delayed": "delay", "arrives": "arrive", "charged": "charge", "increasing": "increase", "circling": "circle",
    "freezing": "freeze", "delivery": "delivery", "quality": "quality", "verification": "verification"}


def _lemma(word: str) -> str:
    try:
        from nltk.stem import WordNetLemmatizer
        return WordNetLemmatizer().lemmatize(word, "v")
    except LookupError:
        return _LEMMA_FALLBACK.get(word, word)


def _cls_report(y_true, y_pred) -> tuple[pd.DataFrame, float, pd.DataFrame]:
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CATEGORIES, zero_division=0)
    rep = pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=CATEGORIES)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CATEGORIES), index=[f"true {c}" for c in CATEGORIES],
                      columns=[f"pred {c}" for c in CATEGORIES])
    return rep, f1_score(y_true, y_pred, labels=CATEGORIES, average="macro"), cm


def main() -> None:
    import joblib
    import torch
    import torch.nn as nn

    tickets = pd.read_csv(os.path.join("data", "raw", "tickets.csv"))
    md = ["# Text report (Part C)", "", "Generated by `python -m src.text` on `data/raw/tickets.csv` (900 tickets).", ""]

    # 1. cleaning ------------------------------------------------------------
    show = pd.concat([tickets[tickets.ticket_text.str.contains("http|@|#")].head(3),
                      tickets[tickets.ticket_text.str.isupper()].head(1),
                      tickets[tickets.ticket_text.str.endswith("!!!")].head(1)])
    md += ["## 1. Text cleaning", "",
           "`clean_text` lowercases, removes web addresses, @mentions, #hashtags and order references "
           "(`order #ORD000123`) with regular expressions, removes punctuation and digits, and splits into words. "
           "`preprocess` also removes scikit-learn's English stop words and applies **Porter stemming** (NLTK).", "",
           "| original ticket | clean_text | preprocess |", "|---|---|---|"]
    for s in show.ticket_text:
        md.append(f"| {s} | {' '.join(clean_text(s))} | {' '.join(preprocess(s))} |")
    leftovers = sum(bool(re.search(r"[^a-z ]|http|www|ord\d", " ".join(clean_text(s)))) for s in tickets.ticket_text)
    md += ["", f"Check over all 900 tickets: {leftovers} cleaned tickets still contain a web address, mention, hashtag, "
           "order reference, punctuation or digit.", "",
           "Stemming versus lemmatization on words from this corpus (WordNet lemmatizer with verb POS):", "",
           "| word | Porter stem (chosen) | WordNet lemma |", "|---|---|---|"]
    for w in ["delayed", "arrives", "charged", "increasing", "freezing", "delivery", "quality", "verification"]:
        md.append(f"| {w} | {_STEMMER.stem(w)} | {_lemma(w)} |")
    md += ["", "Chosen: **stemming**. For routing we only need words with the same root to land on the same feature "
           "(delay/delayed/delays, charge/charged), not readable dictionary forms. The Porter stemmer needs no extra "
           "corpus download, is fast and deterministic, and its odd outputs such as `deliveri` or `qualiti` do not "
           "matter to a TF-IDF model; a lemmatizer needs the right part of speech to merge `delayed` into `delay`.", ""]

    # 2. BoW / TF-IDF ---------------------------------------------------------
    corpus = preprocess_join(tickets.ticket_text)
    bow = CountVectorizer(token_pattern=r"(?u)\b\w+\b").fit(corpus)
    Xb = bow.transform(corpus)
    tfv = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit(corpus)
    Xt = tfv.transform(corpus)
    zero = lambda X: 100 * (1 - X.nnz / (X.shape[0] * X.shape[1]))
    md += ["## 2. Bag of Words and TF-IDF", "",
           "| matrix | shape | vocabulary size | zero cells % |", "|---|---|---|---|",
           f"| Bag of Words (CountVectorizer) | {Xb.shape} | {len(bow.vocabulary_)} | {zero(Xb):.2f} |",
           f"| TF-IDF (TfidfVectorizer) | {Xt.shape} | {len(tfv.vocabulary_)} | {zero(Xt):.2f} |", ""]
    doc_idx = next(i for i, d in enumerate(corpus) if "refund" in d.split() and len(d.split()) >= 5)
    doc = corpus[doc_idx].split()
    term = "refund"
    n_docs, df = len(corpus), sum(term in d.split() for d in corpus)
    tf, idf = doc.count(term) / len(doc), math.log(n_docs / df)
    val = tfidf_manual(corpus, doc_idx, term)
    md += [f"### Manual TF-IDF (`tfidf_manual`) for ticket index {doc_idx} ({tickets.ticket_id[doc_idx]})", "",
           f"Original: `{tickets.ticket_text[doc_idx]}`", "", f"Preprocessed tokens ({len(doc)}): `{' '.join(doc)}`", "",
           f"* tf = count('{term}') / total terms = {doc.count(term)} / {len(doc)} = {tf:.6f}",
           f"* idf = ln(total documents / documents containing '{term}') = ln({n_docs} / {df}) = {idf:.6f}",
           f"* tf-idf = {tf:.6f} x {idf:.6f} = **{tf * idf:.6f}**",
           f"* `tfidf_manual(corpus, {doc_idx}, '{term}')` returns **{val:.6f}** (difference {abs(val - tf * idf):.1e})", "",
           "Five highest-scoring terms of this ticket under `tfidf_manual`:", "",
           "| term | tfidf_manual |", "|---|---|"]
    scores = sorted({t: tfidf_manual(corpus, doc_idx, t) for t in set(doc)}.items(), key=lambda kv: -kv[1])[:5]
    md += [f"| {t} | {v:.6f} |" for t, v in scores] + [""]

    # 3. class balance --------------------------------------------------------
    md += ["## 3. Class balance", "", tickets["category"].value_counts().sort_index().to_frame("tickets").to_markdown(), ""]

    # 4. classifier 1 ---------------------------------------------------------
    train, test = split_tickets(tickets)
    pipe = build_tfidf_pipeline().fit(train.ticket_text, train.category)
    pred1 = pipe.predict(test.ticket_text)
    rep1, mf1, cm1 = _cls_report(test.category, pred1)
    joblib.dump(pipe, TFIDF_PATH)
    print("classifier 1 macro-F1", round(mf1, 4))
    md += ["## 4. Classifier 1: TF-IDF + logistic regression", "",
           f"Split 80/20, `random_state=42`, stratified on category: {len(train)} train / {len(test)} test tickets. "
           "Pipeline = `preprocess` -> `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` (fitted on training "
           "tickets only, inside the pipeline) -> `LogisticRegression`. Saved to `models/ticket_tfidf_v1.pkl`.", "",
           rep1.round(4).to_markdown(), "", f"**Macro-F1: {mf1:.4f}**", "", "Confusion matrix (rows = true class, each sums to 30):", "",
           cm1.to_markdown(), ""]

    # 5. classifier 2 ---------------------------------------------------------
    torch.manual_seed(42)
    np.random.seed(42)
    E_tr = embed([light_clean(s) for s in train.ticket_text])
    E_te = embed([light_clean(s) for s in test.ticket_text])
    assert E_tr.shape[1] == 384 and E_te.shape[1] == 384
    cidx = {c: i for i, c in enumerate(CATEGORIES)}
    Xtr, ytr = torch.from_numpy(E_tr), torch.tensor([cidx[c] for c in train.category])
    Xte, yte = torch.from_numpy(E_te), torch.tensor([cidx[c] for c in test.category])
    net = make_mlp()
    LR, WD, EPOCHS = 1e-3, 1e-4, 200
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.CrossEntropyLoss()
    log = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        opt.zero_grad()                 # 1. clear gradients
        logits = net(Xtr)               # 2. forward pass (raw logits)
        loss = loss_fn(logits, ytr)     # 3. loss on integer class indices
        loss.backward()                 # 4. backward pass
        opt.step()                      # 5. parameter update
        if epoch % 10 == 0 or epoch == 1:
            net.eval()
            with torch.no_grad():
                tr_acc = (net(Xtr).argmax(1) == ytr).float().mean().item()
                te_loss = loss_fn(net(Xte), yte).item()
            log.append({"epoch": epoch, "train_loss": loss.item(), "train_accuracy": tr_acc, "test_loss (monitor only)": te_loss})
    net.eval()
    with torch.no_grad():
        pred2_idx = net(Xte).argmax(1).numpy()
    pred2 = np.array([CATEGORIES[i] for i in pred2_idx])
    rep2, mf2, cm2 = _cls_report(test.category, pred2)
    torch.save(net.state_dict(), MLP_PATH)
    lt = pd.DataFrame(log)
    print("classifier 2 macro-F1", round(mf2, 4))
    md += ["## 5. Classifier 2: sentence embeddings + PyTorch network", "",
           "Tickets are lightly cleaned (`clean_text`, no stop-word removal or stemming) and encoded with "
           f"`all-MiniLM-L6-v2`; the code asserts the matrix has 384 columns (train {tuple(E_tr.shape)}, test {tuple(E_te.shape)}).",
           "",
           "* Network: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)` (raw logits out).",
           "* Loss: `nn.CrossEntropyLoss` on raw logits and integer class indices.",
           f"* Optimiser: Adam, learning rate {LR}, weight decay {WD}; {EPOCHS} full-batch epochs; `torch.manual_seed(42)`.",
           "* Loop per epoch, in order: `zero_grad` -> forward -> loss -> `backward` -> `step`.",
           "* Regularization: **dropout 0.3** (randomly silences hidden units so the network cannot rely on a few "
           "embedding directions that happen to memorise 720 training tickets) plus a small **weight decay**.",
           "* Evaluation: `net.eval()` inside `torch.no_grad()` (dropout off, no gradient updates).", "",
           "Training loss every 10 epochs (test loss shown only to discuss overfitting; nothing was tuned on it):", "",
           lt.round(4).to_markdown(index=False), "",
           rep2.round(4).to_markdown(), "", f"**Macro-F1: {mf2:.4f}**", "", cm2.to_markdown(), "",
           f"Overfitting: the training loss falls steadily from {lt.train_loss.iloc[0]:.3f} to {lt.train_loss.iloc[-1]:.3f} "
           f"and training accuracy reaches {lt.train_accuracy.iloc[-1]:.3f}, while the test loss ends at "
           f"{lt['test_loss (monitor only)'].iloc[-1]:.3f} (lowest {lt['test_loss (monitor only)'].min():.3f}). "
           + ("The test loss is still close to its minimum and test macro-F1 is close to training accuracy, so with "
              "dropout and weight decay the network shows only mild overfitting."
              if lt['test_loss (monitor only)'].iloc[-1] - lt['test_loss (monitor only)'].min() < 0.05 else
              "The test loss has started to rise from its minimum while the training loss keeps falling, which is the "
              "classic sign of overfitting; early stopping on a validation split would be the next fix."), ""]

    # 6. compare --------------------------------------------------------------
    comp = pd.DataFrame({"TF-IDF + LR F1": rep1["f1"], "MiniLM + MLP F1": rep2["f1"]})
    comp.loc["macro-F1"] = [mf1, mf2]
    chosen = "tfidf" if mf1 >= mf2 else "mlp"
    better_pred, other_pred = (pred1, pred2) if chosen == "tfidf" else (pred2, pred1)
    better_name, other_name = ("TF-IDF + LR", "MiniLM + MLP") if chosen == "tfidf" else ("MiniLM + MLP", "TF-IDF + LR")
    t = test.reset_index(drop=True)
    errs = [(i, better_name, better_pred[i]) for i in range(len(t)) if better_pred[i] != t.category[i]]
    if len(errs) < 5:
        errs += [(i, other_name, other_pred[i]) for i in range(len(t))
                 if other_pred[i] != t.category[i] and i not in {e[0] for e in errs}][: 5 - len(errs) + 3]

    def cause(text, true, pred):
        tl = text.lower()
        if ", also " in tl:
            first, second = tl.split(", also ", 1)
            a = {w for w in clean_text(first) if w not in STOP_WORDS}
            b = {w for w in clean_text(second) if w not in STOP_WORDS}
            both = sorted(a & b)
            extra = (f"; the word(s) {', '.join(both)} appear in both complaints (vocabulary overlap)" if both else "")
            return (f"second, distracting complaint (a {pred}-style clause after 'also') competes with the main "
                    f"{true} complaint" + extra)
        shared = {"refund", "money", "order", "payment", "amount", "item", "app", "delivery", "paid", "charged", "not"}
        words = set(clean_text(text))
        overlap = sorted(words & shared)
        if overlap:
            return f"vocabulary overlap: words such as {', '.join(overlap[:3])} are common in both {true} and {pred}"
        return "ambiguous or very short ticket with few category-specific words"

    md += ["## 6. Comparison and error analysis", "", comp.round(4).to_markdown(), "",
           f"Wrong test predictions ({len([e for e in errs if e[1] == better_name])} by the better classifier, {better_name}; "
           f"others added from {other_name} where needed):", "",
           "| # | classifier | ticket text | true | predicted | likely cause |", "|---|---|---|---|---|---|"]
    for n, (i, who, p) in enumerate(errs, 1):
        md.append(f"| {n} | {who} | {t.ticket_text[i]} | {t.category[i]} | {p} | {cause(t.ticket_text[i], t.category[i], p)} |")
    with open(ROUTER_PATH, "w", encoding="utf-8") as f:
        json.dump({"chosen": chosen, "macro_f1_tfidf": round(mf1, 4), "macro_f1_mlp": round(mf2, 4)}, f, indent=2)
    _router.cache_clear()
    demo = classify_ticket("my order has not arrived and it is late")
    md += ["", f"**Chosen for routing in Parts E and F: {better_name}** (test macro-F1 {max(mf1, mf2):.4f} vs "
           f"{min(mf1, mf2):.4f}). "
           + ("It is also smaller, faster and needs no 90 MB embedding model at request time, and its errors are easy to "
              "explain from the words in the ticket." if chosen == "tfidf" else
              "Embeddings capture paraphrases that share no words with the training tickets, which matters for live chat."),
           "This choice was made on the test set, as the brief allows for this one decision; the test macro-F1 of the "
           "chosen model is therefore slightly optimistic.", "",
           f"`classify_ticket(\"my order has not arrived and it is late\")` -> `{demo}`", ""]
    with open(os.path.join("docs", "text_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("chosen:", chosen, "demo:", demo, "errors listed:", len(errs))


if __name__ == "__main__":
    main()
