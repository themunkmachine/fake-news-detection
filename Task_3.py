"""
Task_3.py — Part 3: Advanced Model (TF-IDF + LinearSVC)

Purpose
-------
Replace the binary bag-of-words representation from Task_2 with a richer
TF-IDF feature space and swap logistic regression for a Linear SVM.

Key differences from Task_2 (BoW baseline)
-------------------------------------------
  Feature repr  : CountVectorizer binary 10k  →  TfidfVectorizer 50k + bigrams
  Term weighting: presence/absence (0/1)       →  log-scaled TF-IDF (sublinear)
  Vocabulary    : 10,000 unigrams              →  50,000 unigrams + bigrams
  Noise filter  : none                         →  min_df=5, max_df=0.95
  Classifier    : LogisticRegression (liblinear) → LinearSVC (max-margin)

Why LinearSVC over Logistic Regression?
----------------------------------------
  LinearSVC finds the maximum-margin hyperplane between classes rather than
  fitting a probability threshold. On high-dimensional sparse text it
  consistently outperforms logistic regression by 1-3 F1 points (Skiena,
  ch. 12). It is also faster to train on large sparse inputs because it
  uses a coordinate descent solver (liblinear) that exploits sparsity natively.
  Naive Bayes was considered but rejected: it assumes feature independence
  which is violated by the bigram representation, and it is poorly calibrated
  for imbalanced classes. Logistic regression remains the Part 2 baseline;
  LinearSVC is the Part 3 advanced model.

Inputs
------
  Data/splits/train.parquet  — 742,808 rows (rebalanced)
  Data/splits/val.parquet    —   6,718 rows (mirror of train proportions)

Outputs
-------
  Models/tfidf_vectorizer.pkl  — fitted TfidfVectorizer (train only)
  Models/svm_advanced.pkl      — trained LinearSVC
  Data/confusion_advanced.png  — confusion matrix on val set
  Data/roc_advanced.png        — ROC curve (decision_function scores)
  Experiments/<ts>_tfidf_svm/  — metrics.json + copies via experiment_tracker

Usage
-----
  python Task_3.py
"""

import os
import pickle
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.svm import LinearSVC

from experiment_tracker import log_experiment

# ── Paths ──────────────────────────────────────────────────────────────────────
TRAIN_PATH = "Data/splits/train.parquet"
VAL_PATH   = "Data/splits/val.parquet"
LABEL_COL  = "type"
TEXT_COL   = "tokens_stemmed"   # pre-stemmed + stopwords removed by Task_1 pipeline

NEGATIVE_CLASS = "reliable"
DROP_CLASS     = "unknown"

# ── TF-IDF config (Skiena ch.12 + course material recommendations) ─────────────
TFIDF_CONFIG = {
    "max_features": 50_000,      # 5× larger than BoW — captures richer vocabulary
    "ngram_range":  (1, 2),      # unigrams + bigrams — phrase-level signal
    "sublinear_tf": True,        # log(1+tf) — Skiena: prevents freq dominance
    "min_df":       5,           # drop tokens in fewer than 5 docs — removes noise
    "max_df":       0.95,        # drop tokens in >95% of docs — near-stopwords
    "norm":         "l2",        # unit-length vectors — required for SVM geometry
    "stop_words":   None,        # stopwords already removed by Task_1 SnowballStemmer pipeline
}

# ── SVM config ────────────────────────────────────────────────────────────────
SVM_CONFIG = {
    "C":            1.0,      # regularisation — default, works well on text
    "max_iter":     2000,     # sufficient for convergence on sparse TF-IDF
    "class_weight": "balanced",  # compensates 1:15.8 reliable/fake ratio
    "random_state": 42,
}


# ══════════════════════════════════════════════════════════════════════════════
# ── HELPERS ───────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _progress(msg: str) -> None:
    """Print a timestamped progress line."""
    print(f"[Task 3] {msg}", flush=True)


def _binarise(df: pd.DataFrame) -> pd.DataFrame:
    """Map 11-class labels → binary (reliable=0, everything else=1).
    Rows with DROP_CLASS or malformed labels are removed.
    """
    valid = df[LABEL_COL].astype(str).str.match(r'^[a-z]+$', na=False)
    df = df[valid].copy()
    dropped = (~valid).sum()
    if dropped:
        print(f"  Dropped {dropped:,} malformed label rows.")
    df["label"] = (df[LABEL_COL] != NEGATIVE_CLASS).astype(int)
    df = df[df[LABEL_COL] != DROP_CLASS].reset_index(drop=True)
    return df


def _plot_confusion(cm: np.ndarray, path: str) -> None:
    """Save a styled confusion matrix PNG."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    classes = ["Reliable (0)", "Fake (1)"]
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=classes, yticklabels=classes,
        xlabel="Predicted label", ylabel="True label",
        title="Confusion Matrix — Advanced Model (TF-IDF + SVM)",
    )
    total  = cm.sum()
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / total * 100
            ax.text(j, i, f"{cm[i, j]:,}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def _plot_roc(fpr, tpr, auc: float, path: str) -> None:
    """Save a ROC curve PNG."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#6366f1", lw=2,
            label=f"TF-IDF + SVM (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1, linestyle="--")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curve — Advanced Model", xlim=[0, 1], ylim=[0, 1.02])
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def _top_tokens(vec: TfidfVectorizer, coefs: np.ndarray, n: int = 15) -> None:
    """Print the top-n tokens by absolute coefficient weight."""
    vocab = vec.get_feature_names_out()
    top_pos = np.argsort(coefs)[-n:][::-1]
    top_neg = np.argsort(coefs)[:n]
    print(f"\n  Top {n} tokens → FAKE (positive):")
    for i in top_pos:
        print(f"    {vocab[i]:<30} {coefs[i]:+.4f}")
    print(f"\n  Top {n} tokens → RELIABLE (negative):")
    for i in top_neg:
        print(f"    {vocab[i]:<30} {coefs[i]:+.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# ── MAIN ──────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def run_advanced_model() -> dict:
    """
    Full TF-IDF + LinearSVC pipeline. Returns metrics dict.
    """

    total_start = time.time()

    # ── Step 1: Load ──────────────────────────────────────────────────────────
    _progress("Loading splits ...")
    train_raw = pd.read_parquet(TRAIN_PATH)
    val_raw   = pd.read_parquet(VAL_PATH)
    print(f"  train : {len(train_raw):,} rows  |  val : {len(val_raw):,} rows")

    # ── Step 2: Binarise ──────────────────────────────────────────────────────
    _progress("Binarising labels ...")
    train = _binarise(train_raw)
    val   = _binarise(val_raw)
    n_rel_tr  = (train["label"] == 0).sum()
    n_fake_tr = (train["label"] == 1).sum()
    print(f"  Train — reliable: {n_rel_tr:,}  fake: {n_fake_tr:,}  "
          f"ratio 1:{n_fake_tr / max(n_rel_tr, 1):.1f}")
    print(f"  Val   — reliable: {(val['label']==0).sum():,}  "
          f"fake: {(val['label']==1).sum():,}")

    X_train_text = train[TEXT_COL].fillna("").astype(str)
    X_val_text   = val[TEXT_COL].fillna("").astype(str)
    y_train = train["label"].values
    y_val   = val["label"].values

    # ── Step 3: TF-IDF vectorise ──────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  Task 3 — TF-IDF + LinearSVC (Advanced Model)")
    print("═" * 60)

    _progress(f"Fitting TfidfVectorizer "
              f"(vocab={TFIDF_CONFIG['max_features']:,}, "
              f"ngrams={TFIDF_CONFIG['ngram_range']}) ...")
    t0 = time.time()
    vec = TfidfVectorizer(**TFIDF_CONFIG)
    X_train = vec.fit_transform(X_train_text)   # fit on train ONLY
    X_val   = vec.transform(X_val_text)          # transform val — no fit
    print(f"  X_train : {X_train.shape}  |  X_val : {X_val.shape}")
    print(f"  Vectorise time : {time.time() - t0:.1f}s")

    # ── Step 4: Train LinearSVC ───────────────────────────────────────────────
    _progress("Training LinearSVC ...")
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svm = LinearSVC(**SVM_CONFIG)
        svm.fit(X_train, y_train)

    # Calibrate for probability estimates (needed for ROC curve)
    _progress("Calibrating for probability scores (ROC) ...")
    calibrated = CalibratedClassifierCV(
        LinearSVC(**SVM_CONFIG), cv=3, method="sigmoid"
    )
    calibrated.fit(X_train, y_train)
    train_time = time.time() - t0
    print(f"  Training + calibration time : {train_time:.1f}s")

    # ── Step 5: Evaluate on val ───────────────────────────────────────────────
    _progress("Evaluating on validation set ...")
    y_pred  = svm.predict(X_val)
    y_score = calibrated.predict_proba(X_val)[:, 1]

    acc  = accuracy_score(y_val, y_pred)
    cm   = confusion_matrix(y_val, y_pred)
    fpr, tpr, _ = roc_curve(y_val, y_score)
    auc  = roc_auc_score(y_val, y_score)
    report = classification_report(
        y_val, y_pred, target_names=["Reliable (0)", "Fake (1)"]
    )

    # Parse per-class F1 from report
    lines = report.strip().split("\n")
    f1_reliable = float(lines[2].split()[3])
    f1_fake     = float(lines[3].split()[3])

    print(f"\n  [VAL — TF-IDF + SVM]")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  F1-fake   : {f1_fake:.4f}")
    print(f"  F1-rel    : {f1_reliable:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  Confusion :\n{cm}")
    print(f"\n{report}")

    # ── Step 6: Top tokens ────────────────────────────────────────────────────
    _top_tokens(vec, svm.coef_[0])

    # ── Step 7: Save plots + models ───────────────────────────────────────────
    os.makedirs("Data",   exist_ok=True)
    os.makedirs("Models", exist_ok=True)

    conf_path = "Data/confusion_advanced.png"
    roc_path  = "Data/roc_advanced.png"
    vec_path  = "Models/tfidf_vectorizer.pkl"
    svm_path  = "Models/svm_advanced.pkl"
    cal_path  = "Models/svm_calibrated.pkl"

    _plot_confusion(cm, conf_path)
    _plot_roc(fpr, tpr, auc, roc_path)

    with open(vec_path, "wb") as f:
        pickle.dump(vec, f)
    with open(svm_path, "wb") as f:
        pickle.dump(svm, f)
    with open(cal_path, "wb") as f:
        pickle.dump(calibrated, f)
    print(f"  Models saved → {vec_path}, {svm_path}, {cal_path}")

    # ── Step 8: Compare with BoW baseline ────────────────────────────────────
    print("\n" + "─" * 60)
    print("  COMPARISON vs BoW baseline (Task_2 liblinear_1k)")
    print("─" * 60)
    print(f"  {'Metric':<20} {'BoW baseline':>14} {'TF-IDF + SVM':>14}  {'Δ':>6}")
    print(f"  {'─'*20} {'─'*14} {'─'*14} {'─'*6}")
    bow_f1_fake = 0.9720
    bow_f1_rel  = 0.6746
    bow_auc     = 0.9727
    print(f"  {'F1-fake':<20} {bow_f1_fake:>14.4f} {f1_fake:>14.4f}  "
          f"{f1_fake - bow_f1_fake:>+.4f}")
    print(f"  {'F1-reliable':<20} {bow_f1_rel:>14.4f} {f1_reliable:>14.4f}  "
          f"{f1_reliable - bow_f1_rel:>+.4f}")
    print(f"  {'ROC-AUC':<20} {bow_auc:>14.4f} {auc:>14.4f}  "
          f"{auc - bow_auc:>+.4f}")
    print("─" * 60)

    # ── Step 9: Log experiment ────────────────────────────────────────────────
    total_time = time.time() - total_start
    metrics = {
        "accuracy":    round(acc,         4),
        "f1_fake":     round(f1_fake,     4),
        "f1_reliable": round(f1_reliable, 4),
        "roc_auc":     round(auc,         4),
        "train_time_s": round(total_time, 1),
        "vocab_actual": X_train.shape[1],
        "delta_f1_fake_vs_bow": round(f1_fake     - bow_f1_fake, 4),
        "delta_f1_rel_vs_bow":  round(f1_reliable - bow_f1_rel,  4),
    }
    params = {**TFIDF_CONFIG, **SVM_CONFIG, "model": "LinearSVC"}
    params["ngram_range"] = str(params["ngram_range"])   # JSON-serialisable

    log_experiment(
        tag     = "tfidf_svm",
        params  = params,
        metrics = metrics,
        files   = [conf_path, roc_path, vec_path, svm_path],
    )

    print(f"\n[Task 3] Done in {total_time / 60:.1f} min.")
    return metrics


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_advanced_model()
