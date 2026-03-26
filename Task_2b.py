"""
Task_2b.py — Naive Bayes Classifier (ComplementNB, Advanced)

Purpose
-------
Alternative to Task_2 (BoW + LR). Uses ComplementNB which is specifically
designed for imbalanced text classification. Trains on the complement of
each class — the model for class C is built from all documents NOT in C,
making it more robust when one class dominates (reliable is outnumbered 15:1).

Why ComplementNB over MultinomialNB?
--------------------------------------
  MultinomialNB estimates P(word | class) directly. With heavy imbalance the
  reliable class has far fewer examples, so its probability estimates are noisy.
  ComplementNB inverts this: it estimates how well a document fits everything
  EXCEPT the target class. This produces better-calibrated weights for minority
  classes (Rennie et al., 2003; Skiena ch. 12).

Why alpha=0.05?
---------------
  Default alpha=1.0 (Laplace smoothing) assigns high weight to every unseen
  word, diluting rare but informative stems like "misstat", "ecumen", "nyt".
  alpha=0.05 applies weaker smoothing so low-frequency reliable signals get
  real probability mass. norm=False because TF-IDF already applies l2
  normalisation — a second norm collapses all weights to ~0.0000 (double-norm
  failure). Document-length bias is already handled by TF-IDF sublinear_tf.

Inputs
------
  Data/splits/train.parquet  — 742,808 rows (rebalanced)
  Data/splits/val.parquet    —  99,500 rows (true distribution)

Outputs
-------
  Models/nb_vectorizer.pkl    — fitted TfidfVectorizer (train only)
  Models/nb_model.pkl         — trained ComplementNB
  Data/confusion_nb.png       — confusion matrix (count + %)
  Data/roc_nb.png             — ROC curve (predict_proba — native, no calibration needed)
  Experiments/<ts>_nb_adv/    — metrics.json via experiment_tracker

Usage
-----
  python Task_2b.py
"""

import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import ComplementNB

from experiment_tracker import log_experiment

# ── Paths ──────────────────────────────────────────────────────────────────────
TRAIN_PATH = "Data/splits/train.parquet"
VAL_PATH   = "Data/splits/val.parquet"
LABEL_COL  = "type"
TEXT_COL   = "tokens_stemmed"

NEGATIVE_CLASS = "reliable"
DROP_CLASS     = "unknown"

# ── TF-IDF config ──────────────────────────────────────────────────────────────
# Identical to Task_3 so results are directly comparable.
TFIDF_CONFIG = {
    "max_features": 50_000,
    "ngram_range":  (1, 2),
    "sublinear_tf": True,
    "min_df":       5,
    "max_df":       0.95,
    "norm":         "l2",
    "stop_words":   None,    # stopwords removed upstream by Task_1
}

# ── NB config ──────────────────────────────────────────────────────────────────
NB_CONFIG = {
    "alpha": 0.05,   # weak smoothing — lets rare reliable stems contribute signal
    "norm":  False,  # TF-IDF already l2-normalised — second norm collapses weights to 0
}


# ══════════════════════════════════════════════════════════════════════════════
# ── HELPERS ───────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _progress(msg: str) -> None:
    print(f"[Task 2b] {msg}", flush=True)


def _binarise(df: pd.DataFrame) -> pd.DataFrame:
    valid = df[LABEL_COL].astype(str).str.match(r'^[a-z]+$', na=False)
    df = df[valid].copy()
    dropped = (~valid).sum()
    if dropped:
        print(f"  Dropped {dropped:,} malformed label rows.")
    df["label"] = (df[LABEL_COL] != NEGATIVE_CLASS).astype(int)
    df = df[df[LABEL_COL] != DROP_CLASS].reset_index(drop=True)
    return df


def _plot_confusion(cm: np.ndarray, path: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    classes = ["Reliable (0)", "Fake (1)"]
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=classes, yticklabels=classes,
        xlabel="Predicted label", ylabel="True label",
        title="Confusion Matrix — NB (ComplementNB + TF-IDF)",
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
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#10b981", lw=2,
            label=f"ComplementNB (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1, linestyle="--")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curve — NB Advanced", xlim=[0, 1], ylim=[0, 1.02])
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def _top_tokens(vec: TfidfVectorizer, nb: ComplementNB, n: int = 15) -> None:
    """Print top-n tokens by log-probability weight difference (fake − reliable)."""
    vocab = vec.get_feature_names_out()
    # feature_log_prob_: shape (n_classes, n_features); class 0=reliable, 1=fake
    diff = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    top_fake = np.argsort(diff)[-n:][::-1]
    top_rel  = np.argsort(diff)[:n]
    print(f"\n  Top {n} tokens → FAKE:")
    for i in top_fake:
        print(f"    {vocab[i]:<35} {diff[i]:+.4f}")
    print(f"\n  Top {n} tokens → RELIABLE:")
    for i in top_rel:
        print(f"    {vocab[i]:<35} {diff[i]:+.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# ── MAIN ──────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def run_nb_model() -> dict:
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
    n_rel  = (train["label"] == 0).sum()
    n_fake = (train["label"] == 1).sum()
    print(f"  Train — reliable: {n_rel:,}  fake: {n_fake:,}  ratio 1:{n_fake/max(n_rel,1):.1f}")
    print(f"  Val   — reliable: {(val['label']==0).sum():,}  fake: {(val['label']==1).sum():,}")

    X_train_text = train[TEXT_COL].fillna("").astype(str)
    X_val_text   = val[TEXT_COL].fillna("").astype(str)
    y_train = train["label"].values
    y_val   = val["label"].values

    # ── Step 3: TF-IDF vectorise ──────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  Task 2b — ComplementNB + TF-IDF (Advanced NB)")
    print("═" * 60)

    _progress(f"Fitting TfidfVectorizer (vocab={TFIDF_CONFIG['max_features']:,}) ...")
    t0 = time.time()
    vec = TfidfVectorizer(**TFIDF_CONFIG)
    X_train = vec.fit_transform(X_train_text)
    X_val   = vec.transform(X_val_text)
    print(f"  X_train : {X_train.shape}  |  X_val : {X_val.shape}")
    print(f"  Vectorise time : {time.time() - t0:.1f}s")

    # ── Step 4: Train ComplementNB ────────────────────────────────────────────
    # NB requires non-negative inputs. TF-IDF with l2 norm produces values in
    # [0, 1], so no transformation needed.
    _progress(f"Training ComplementNB (alpha={NB_CONFIG['alpha']}, norm={NB_CONFIG['norm']}) ...")
    t0 = time.time()
    nb = ComplementNB(**NB_CONFIG)
    nb.fit(X_train, y_train)
    train_time = time.time() - t0
    print(f"  Training time : {train_time:.1f}s")

    # ── Step 5: Evaluate ──────────────────────────────────────────────────────
    _progress("Evaluating on validation set ...")
    y_pred  = nb.predict(X_val)
    y_score = nb.predict_proba(X_val)[:, 1]   # native probability — no calibration needed

    acc = accuracy_score(y_val, y_pred)
    cm  = confusion_matrix(y_val, y_pred)
    fpr, tpr, _ = roc_curve(y_val, y_score)
    auc = roc_auc_score(y_val, y_score)
    report = classification_report(
        y_val, y_pred, target_names=["Reliable (0)", "Fake (1)"]
    )

    lines = report.strip().split("\n")
    f1_reliable = float(lines[2].split()[3])
    f1_fake     = float(lines[3].split()[3])
    macro_f1    = (f1_fake + f1_reliable) / 2

    print(f"\n  [VAL — ComplementNB]")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  F1-fake   : {f1_fake:.4f}")
    print(f"  F1-rel    : {f1_reliable:.4f}")
    print(f"  Macro F1  : {macro_f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  Confusion :\n{cm}")
    print(f"\n{report}")

    # ── Step 6: Top tokens ────────────────────────────────────────────────────
    _top_tokens(vec, nb)

    # ── Step 7: Save plots + models ───────────────────────────────────────────
    os.makedirs("Data",   exist_ok=True)
    os.makedirs("Models", exist_ok=True)

    conf_path = "Data/confusion_nb.png"
    roc_path  = "Data/roc_nb.png"
    vec_path  = "Models/nb_vectorizer.pkl"
    nb_path   = "Models/nb_model.pkl"

    _plot_confusion(cm, conf_path)
    _plot_roc(fpr, tpr, auc, roc_path)

    with open(vec_path, "wb") as f:
        pickle.dump(vec, f)
    with open(nb_path, "wb") as f:
        pickle.dump(nb, f)
    print(f"  Models saved → {vec_path}, {nb_path}")

    # ── Step 8: Comparison table ──────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  COMPARISON vs BoW baseline (Task_2) and SVM (Task_3)")
    print("─" * 60)
    bow_macro = 0.91
    svm_macro = None   # fill after Task_3 run
    print(f"  {'Model':<25} {'Macro F1':>10} {'AUC':>10}")
    print(f"  {'─'*25} {'─'*10} {'─'*10}")
    print(f"  {'BoW + LR (Task_2)':<25} {bow_macro:>10.4f}  {'0.9759':>9}")
    print(f"  {'ComplementNB (Task_2b)':<25} {macro_f1:>10.4f}  {auc:>10.4f}")
    if svm_macro:
        print(f"  {'TF-IDF + SVM (Task_3)':<25} {svm_macro:>10.4f}")
    print("─" * 60)

    # ── Step 9: Log experiment ────────────────────────────────────────────────
    total_time = time.time() - total_start
    metrics = {
        "accuracy":     round(acc,        4),
        "macro_f1":     round(macro_f1,   4),
        "f1_fake":      round(f1_fake,    4),
        "f1_reliable":  round(f1_reliable,4),
        "roc_auc":      round(auc,        4),
        "train_time_s": round(train_time, 1),
        "vocab_actual": X_train.shape[1],
    }
    params = {
        **TFIDF_CONFIG,
        **NB_CONFIG,
        "model":       "ComplementNB",
        "ngram_range": str(TFIDF_CONFIG["ngram_range"]),
    }

    log_experiment(
        tag     = "nb_adv",
        params  = params,
        metrics = metrics,
        files   = [conf_path, roc_path, vec_path, nb_path],
    )

    print(f"\n[Task 2b] Done in {total_time / 60:.1f} min.")
    return metrics


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_nb_model()
