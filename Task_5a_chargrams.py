"""
Task_5a_chargrams.py — Char N-gram Feature Experiment

Purpose
-------
Tests whether character-level n-grams improve fake-news detection beyond
word-level TF-IDF. Char n-grams capture stylistic signals that word tokens miss:
  · ALL-CAPS sequences     ("BREAKING!!!", "EXPOSED")
  · Repeated punctuation   ("!!!!", "???")
  · Spelling errors        (misspellings common in low-quality content)
  · Deliberate obfuscation ("f@ke", "st0ry")
  · Sub-word morphology    ("tion", "ism", "ology" — genre markers)

These are domain-agnostic features. Unlike word TF-IDF (which learned adblock
popup text), char n-grams reflect writing quality, not website infrastructure.
This experiment tests whether they close the LIAR domain gap.

Three configurations are compared:
  (A) Word TF-IDF only         — baseline (Task_3 / Task_3b result)
  (B) Char (3,5) n-grams only  — pure char signal
  (C) Word + Char combined     — concatenated sparse matrix (hstack)

All three use LinearSVC for speed. The best config is saved for Task_4 eval.

Decision tree reference
-----------------------
  Decision Tree → Feature Extraction (parallel branch) → OPTIONAL: Char n-grams
  "analyzer=char_wb · (3,5) · captures ALL CAPS, punctuation abuse"

Inputs
------
  Data/splits/train.parquet   — tokens_stemmed (char vec uses content directly)
  Data/splits/val.parquet     — for evaluation

Note on text column
-------------------
  Char n-grams are applied to the STEMMED text (tokens_stemmed) to stay
  consistent with the word-TF-IDF pipeline. For best char results one would
  apply them to the raw cleaned text (content column) to preserve capitalisation
  and punctuation — flagged as a future improvement.

Outputs
-------
  Models/char_vectorizer.pkl      — fitted CharTfidfVectorizer
  Models/char_svm.pkl             — LinearSVC trained on char features
  Models/combined_svm.pkl         — LinearSVC trained on word+char combined
  Data/confusion_char_only.png    — confusion matrix char-only model
  Data/confusion_combined.png     — confusion matrix combined model
  Experiments/task5a_chargrams_<date>.txt — run log

Usage
-----
  python Task_5a_chargrams.py
  # ~20-40 min depending on CPU (char vectorisation is slower than word)
"""

import os
import pickle
import warnings
from datetime import date
from time import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from experiment_tracker import log_experiment

# ── Paths ──────────────────────────────────────────────────────────────────────
TRAIN_PATH = "Data/splits/train.parquet"
VAL_PATH   = "Data/splits/val.parquet"
TEXT_COL   = "tokens_stemmed"
LABEL_COL  = "type"
DROP_CLASS = "unknown"
NEG_CLASS  = "reliable"

os.makedirs("Models",       exist_ok=True)
os.makedirs("Data",         exist_ok=True)
os.makedirs("Experiments",  exist_ok=True)

# ── Vectoriser configs ─────────────────────────────────────────────────────────
WORD_CONFIG = dict(
    analyzer     = "word",
    ngram_range  = (1, 2),
    max_features = 50_000,
    sublinear_tf = True,
    min_df       = 5,
    max_df       = 0.95,
    norm         = "l2",
)

CHAR_CONFIG = dict(
    analyzer     = "char_wb",    # char_wb pads word boundaries with space
    ngram_range  = (3, 5),       # tri-, quad-, penta-grams
    max_features = 100_000,      # char space is much larger than word space
    sublinear_tf = True,
    min_df       = 10,           # higher min_df — chars are very frequent
    max_df       = 0.95,
    norm         = "l2",
)

SVM_CONFIG = dict(
    C            = 1.0,
    class_weight = "balanced",
    max_iter     = 2_000,
    dual         = False,
    random_state = 42,
)

# Char/combined use LR(saga) — converges in ~20 iters on large sparse text,
# vs LibLinear's 2000 feature-coordinate iterations on 100k-dim matrices.
LR_CONFIG = dict(
    solver       = "saga",
    C            = 1.0,
    class_weight = "balanced",
    max_iter     = 200,
    random_state = 42,
    n_jobs       = -1,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _progress(msg: str) -> None:
    print(f"[Task 5a] {msg}", flush=True)


def _binarise(df: pd.DataFrame) -> pd.DataFrame:
    valid = df[LABEL_COL].astype(str).str.match(r"^[a-z]+$", na=False)
    df = df[valid].copy()
    df = df[df[LABEL_COL] != DROP_CLASS].copy()
    df["label"] = (df[LABEL_COL] != NEG_CLASS).astype(int)
    return df.reset_index(drop=True)


def _evaluate(name: str, vec, clf, X_text, y_true, conf_path: str) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X     = vec.transform(X_text.fillna("").astype(str))
        y_pred = clf.predict(X)

    # AUC — prefer predict_proba (LR), fall back to decision_function (LinearSVC)
    y_score = None
    if hasattr(clf, "predict_proba"):
        try:
            y_score = clf.predict_proba(X)[:, 1]
        except Exception:
            pass
    elif hasattr(clf, "decision_function"):
        try:
            y_score = clf.decision_function(X)
        except Exception:
            pass

    f1_fake = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_rel  = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    macro   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    auc     = roc_auc_score(y_true, y_score) if y_score is not None else float("nan")

    print(f"\n  {name}")
    print(classification_report(y_true, y_pred,
          target_names=["Reliable (0)", "Fake (1)"], zero_division=0))
    print(f"  macro F1={macro:.4f}  F1-fake={f1_fake:.4f}  "
          f"F1-rel={f1_rel:.4f}  AUC={auc:.4f}")

    # Confusion matrix plot
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    classes = ["Reliable", "Fake"]
    ax.set(xticks=[0,1], yticks=[0,1], xticklabels=classes, yticklabels=classes,
           xlabel="Predicted", ylabel="True", title=name)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = cm[i,j] / cm.sum() * 100
            ax.text(j, i, f"{cm[i,j]:,}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i,j] > thresh else "black",
                    fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(conf_path, dpi=150, bbox_inches="tight")
    plt.close()
    _progress(f"Saved → {conf_path}")

    return dict(name=name, f1_fake=f1_fake, f1_rel=f1_rel, macro_f1=macro, auc=auc)


def _train_svm(X_train, y_train):
    """Train LinearSVC — used for word baseline only (reuses Task_3 model)."""
    clf = LinearSVC(**SVM_CONFIG)
    clf.fit(X_train, y_train)
    return clf


def _train_lr(X_train, y_train):
    """Train LR(saga) for char/combined — fast convergence on large sparse matrices."""
    clf = LogisticRegression(**LR_CONFIG)
    clf.fit(X_train, y_train)
    return clf


# ══════════════════════════════════════════════════════════════════════════════
# ── MAIN ──────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    t0 = time()
    run_date = date.today().isoformat()
    log_path = f"Experiments/task5a_chargrams_{run_date}.txt"

    print("═" * 70)
    print("  Task 5a — Char N-gram Feature Experiment")
    print("  Comparing: word TF-IDF vs char (3,5) vs word+char combined")
    print("═" * 70)

    # ── Step 1: Load data ──────────────────────────────────────────────────────
    _progress("Loading train / val parquets …")
    train = _binarise(pd.read_parquet(TRAIN_PATH))
    val   = _binarise(pd.read_parquet(VAL_PATH))

    X_train_text = train[TEXT_COL].fillna("").astype(str)
    y_train      = train["label"].values
    X_val_text   = val[TEXT_COL].fillna("").astype(str)
    y_val        = val["label"].values

    print(f"  Train: {len(train):,} rows  "
          f"fake={( y_train==1).sum():,}  reliable={(y_train==0).sum():,}")
    print(f"  Val:   {len(val):,} rows    "
          f"fake={(y_val==1).sum():,}  reliable={(y_val==0).sum():,}")

    results = []

    # ── Step 2: Word TF-IDF baseline (reload Task_3 vectorizer) ───────────────
    print("\n" + "═" * 70)
    print("  (A) WORD TF-IDF BASELINE — reload Task_3 vectorizer")
    print("═" * 70)

    word_vec_path = "Models/tfidf_vectorizer.pkl"
    svm_path      = "Models/svm_advanced.pkl"
    svm_cal_path  = "Models/svm_calibrated.pkl"

    if os.path.exists(word_vec_path) and os.path.exists(svm_cal_path):
        with open(word_vec_path, "rb") as f: word_vec = pickle.load(f)
        with open(svm_cal_path,  "rb") as f: svm_cal  = pickle.load(f)
        _progress("Reusing saved Task_3 word-TF-IDF + SVM …")
        X_val_word = word_vec.transform(X_val_text)
        r = _evaluate("(A) Word TF-IDF + SVM", word_vec, svm_cal,
                      X_val_text, y_val, "Data/confusion_word_baseline.png")
        results.append(r)
    else:
        _progress("Task_3 models not found — run Task_3.py first. Skipping (A).")

    # ── Step 3: Char n-gram vectorizer ────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  (B) CHAR (3,5) N-GRAMS — fit + train")
    print("  analyzer=char_wb · max_features=100k · sublinear_tf=True")
    print("═" * 70)

    char_vec_path = "Models/char_vectorizer.pkl"
    if os.path.exists(char_vec_path):
        _progress("Checkpoint found — loading saved char vectorizer (skipping re-fit) …")
        with open(char_vec_path, "rb") as f: char_vec = pickle.load(f)
        X_train_char = char_vec.transform(X_train_text)
    else:
        _progress("Fitting char TF-IDF vectorizer on train …")
        t_char = time()
        char_vec = TfidfVectorizer(**CHAR_CONFIG)
        X_train_char = char_vec.fit_transform(X_train_text)
        _progress(f"Char vectorisation done — {time()-t_char:.0f}s  "
                  f"shape={X_train_char.shape}")
        # ── Checkpoint: save vectorizer before slow SVM training ──────────────
        with open(char_vec_path, "wb") as f: pickle.dump(char_vec, f)
        _progress("Checkpoint saved → Models/char_vectorizer.pkl")

    _progress("Training LR(saga) on char features …")
    t_svm = time()
    char_svm = _train_lr(X_train_char, y_train)
    _progress(f"Char LR trained — {time()-t_svm:.0f}s")

    with open("Models/char_svm.pkl", "wb") as f: pickle.dump(char_svm, f)

    X_val_char = char_vec.transform(X_val_text)
    r = _evaluate("(B) Char (3,5) TF-IDF + SVM", char_vec, char_svm,
                  X_val_text, y_val, "Data/confusion_char_only.png")
    results.append(r)

    # ── Step 4: Combined word + char ──────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  (C) WORD + CHAR COMBINED — hstack sparse matrices")
    print("═" * 70)

    if os.path.exists(word_vec_path):
        _progress("Building combined feature matrix (hstack word + char) …")
        X_train_word = word_vec.transform(X_train_text)
        X_train_comb = hstack([X_train_word, X_train_char], format="csr")
        X_val_comb   = hstack([word_vec.transform(X_val_text), X_val_char],
                               format="csr")
        _progress(f"Combined shape: {X_train_comb.shape}")

        _progress("Training LR(saga) on combined features …")
        t_comb = time()
        comb_svm = _train_lr(X_train_comb, y_train)
        _progress(f"Combined LR trained — {time()-t_comb:.0f}s")

        with open("Models/combined_svm.pkl", "wb") as f: pickle.dump(comb_svm, f)

        # For evaluation we need a custom transform — wrap as a lambda dict
        class CombinedVec:
            """Wraps word+char vectorizers for the _evaluate helper."""
            def __init__(self, wv, cv):
                self._w, self._c = wv, cv
            def transform(self, X):
                return hstack([self._w.transform(X), self._c.transform(X)],
                              format="csr")

        comb_vec = CombinedVec(word_vec, char_vec)
        r = _evaluate("(C) Word+Char Combined + SVM", comb_vec, comb_svm,
                      X_val_text, y_val, "Data/confusion_combined.png")
        results.append(r)
    else:
        _progress("Skipping (C) — Task_3 word vectorizer not found.")

    # ── Step 5: Comparison table ───────────────────────────────────────────────
    total_time = time() - t0
    print("\n" + "═" * 70)
    print("  COMPARISON — CHAR N-GRAM EXPERIMENT (val set)")
    print("═" * 70)
    print(f"  {'Model':<36} {'F1-fake':>8} {'F1-rel':>8} {'MacroF1':>9} {'AUC':>8}")
    print("  " + "─" * 75)
    for r in results:
        auc = f"{r['auc']:.4f}" if not np.isnan(r["auc"]) else "    n/a"
        print(f"  {r['name']:<36} {r['f1_fake']:>8.4f} {r['f1_rel']:>8.4f} "
              f"{r['macro_f1']:>9.4f} {auc:>8}")

    if len(results) >= 2:
        best = max(results, key=lambda x: x["macro_f1"])
        print(f"\n  Best config: {best['name']}  macro F1={best['macro_f1']:.4f}")
        word_result = next((r for r in results if "Word TF-IDF" in r["name"]), None)
        char_result = next((r for r in results if "Char (3,5)" in r["name"]), None)
        if word_result and char_result:
            delta = char_result["macro_f1"] - word_result["macro_f1"]
            print(f"  Char vs Word delta: {delta:+.4f}")
            if delta > 0:
                print("  ✓ Char n-grams improve over word TF-IDF")
            else:
                print("  Word TF-IDF still leads — char features add noise on stemmed text")
                print("  Tip: apply char vec to unstemmed 'content' column for better results")

    print(f"\n  Total time: {total_time/60:.1f} min")
    print(f"  Log: {log_path}")

    log_experiment(
        tag     = "task5a_chargrams",
        params  = {"char_ngrams": "(3,5)", "char_max_features": 100_000,
                   "word_max_features": 50_000, "svm_C": 1.0},
        metrics = {r["name"]: r["macro_f1"] for r in results},
        files   = ["Data/confusion_char_only.png", "Data/confusion_combined.png"],
    )
    print("\n[Task 5a] Done.")


if __name__ == "__main__":
    main()
