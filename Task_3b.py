"""
Task_3b.py — Neural Network Classifier (MLPClassifier, Advanced)

Purpose
-------
Alternative to Task_3 (TF-IDF + LinearSVC). Uses a 3-layer MLP on the same
TF-IDF feature matrix. Unlike SVM (linear boundary) and NB (independence
assumption), the MLP learns non-linear combinations of TF-IDF features through
two hidden layers, potentially capturing patterns that require feature interaction
(e.g. the co-occurrence of "breaking" AND "share" as a stronger fake signal than
either alone).

Architecture
------------
  Input layer  :  50,000 units (TF-IDF features)
  Hidden 1     :    512 units  ReLU
  Hidden 2     :    256 units  ReLU
  Hidden 3     :    128 units  ReLU
  Output layer :      2 units  softmax → P(reliable), P(fake)

Why alpha=0.0001 (L2 weight decay)?
-------------------------------------
  The input space has 50,000 dimensions but only ~657k training examples.
  Without regularisation, the network can memorise training patterns that do
  not generalise. L2 penalty adds alpha × sum(w²) to the loss, penalising
  large weights and encouraging the model to spread signal across many features
  rather than overfitting to a few high-weight paths.

  alpha=0.0001 is intentionally weak — we want the MLP to learn rich
  representations while staying regularised. Stronger alpha (e.g. 0.01)
  would push the MLP toward the same linear boundary as LR/SVM.

Why batch_size=512?
--------------------
  MLP training on sparse matrices works via mini-batch SGD. Each batch of 512
  rows is converted to dense internally (~200 MB at 50k features × float32).
  Larger batches (2048+) exceed safe RAM headroom at 24 GB; smaller batches
  (<128) increase noise and slow convergence.

Why early_stopping=True?
-------------------------
  With max_iter=500 the MLP could overfit if the dataset is small relative to
  capacity. early_stopping reserves 10% of training data as an internal
  validation set and stops when val loss stops improving for n_iter_no_change=10
  consecutive epochs. This avoids overfitting without manual epoch selection.

Inputs
------
  Data/splits/train.parquet  — 742,808 rows (rebalanced)
  Data/splits/val.parquet    —  99,500 rows (true distribution)

Outputs
-------
  Models/mlp_vectorizer.pkl   — fitted TfidfVectorizer (train only)
  Models/mlp_model.pkl        — trained MLPClassifier
  Data/confusion_mlp.png      — confusion matrix (count + %)
  Data/roc_mlp.png            — ROC curve (predict_proba — native)
  Experiments/<ts>_mlp_adv/   — metrics.json via experiment_tracker

Usage
-----
  python Task_3b.py   (~30-45 min on CPU)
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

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

# ── MLP config ─────────────────────────────────────────────────────────────────
MLP_CONFIG = {
    "hidden_layer_sizes": (512, 256, 128),  # 3-layer: wide → narrow → narrow
    "activation":         "relu",           # ReLU avoids vanishing gradients
    "solver":             "adam",           # adaptive LR — standard for text MLP
    "alpha":              0.001,            # L2 weight decay — strengthened: MLP has no class_weight, higher alpha compensates
    "batch_size":         512,              # safe for 24GB RAM at 50k features
    "max_iter":           500,              # hard cap — early stopping triggers sooner
    "early_stopping":     True,            # stop when internal val loss plateaus
    "validation_fraction":0.1,             # 10% of train used for early stopping
    "n_iter_no_change":   10,              # epochs with no improvement before stop
    "random_state":       42,
    "verbose":            True,            # print loss per epoch
}


# ══════════════════════════════════════════════════════════════════════════════
# ── HELPERS ───────────────────────────────────────────════════════════════════
# ══════════════════════════════════════════════════════════════════════════════

def _progress(msg: str) -> None:
    print(f"[Task 3b] {msg}", flush=True)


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
        title="Confusion Matrix — MLP (Neural Network)",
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
    ax.plot(fpr, tpr, color="#f59e0b", lw=2,
            label=f"MLP Neural Network (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1, linestyle="--")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curve — MLP Advanced", xlim=[0, 1], ylim=[0, 1.02])
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def _plot_loss_curve(mlp: MLPClassifier, path: str) -> None:
    """Save training loss curve — shows convergence and early stopping point."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(mlp.loss_curve_, color="#f59e0b", lw=2, label="Train loss")
    if hasattr(mlp, "validation_scores_") and mlp.validation_scores_ is not None:
        ax.plot(mlp.validation_scores_, color="#6366f1", lw=2,
                linestyle="--", label="Val score")
    stopped_at = len(mlp.loss_curve_)
    ax.axvline(stopped_at - 1, color="#ef4444", lw=1, linestyle=":",
               label=f"Stopped @ epoch {stopped_at}")
    ax.set(xlabel="Epoch", ylabel="Loss / Score",
           title="MLP Training Loss Curve")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# ── MAIN ──────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def run_mlp_model() -> dict:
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
    print("  Task 3b — MLP Neural Network (Advanced)")
    print(f"  Architecture: {MLP_CONFIG['hidden_layer_sizes']}")
    print("═" * 60)

    _progress(f"Fitting TfidfVectorizer (vocab={TFIDF_CONFIG['max_features']:,}) ...")
    t0 = time.time()
    vec = TfidfVectorizer(**TFIDF_CONFIG)
    X_train = vec.fit_transform(X_train_text)
    X_val   = vec.transform(X_val_text)
    print(f"  X_train : {X_train.shape}  |  X_val : {X_val.shape}")
    print(f"  Vectorise time : {time.time() - t0:.1f}s")

    # ── Step 4: Train MLP ─────────────────────────────────────────────────────
    _progress("Training MLPClassifier (this will take ~30-45 min) ...")
    _progress(f"  layers={MLP_CONFIG['hidden_layer_sizes']}  "
              f"alpha={MLP_CONFIG['alpha']}  batch={MLP_CONFIG['batch_size']}  "
              f"early_stopping={MLP_CONFIG['early_stopping']}")
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlp = MLPClassifier(**MLP_CONFIG)
        # MLPClassifier has no class_weight parameter — use sample_weight instead
        # to give the 39k reliable samples 15× the weight of fake samples
        sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
        mlp.fit(X_train, y_train, sample_weight=sample_weights)
    train_time = time.time() - t0

    converged = mlp.n_iter_ < MLP_CONFIG["max_iter"]
    print(f"\n  Training time   : {train_time:.1f}s  ({train_time/60:.1f} min)")
    print(f"  Epochs run      : {mlp.n_iter_}")
    print(f"  Early stopped   : {converged}")
    print(f"  Final loss      : {mlp.loss_:.6f}")

    # ── Step 5: Evaluate ──────────────────────────────────────────────────────
    _progress("Evaluating on validation set ...")
    y_pred  = mlp.predict(X_val)
    y_score = mlp.predict_proba(X_val)[:, 1]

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

    print(f"\n  [VAL — MLP]")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  F1-fake   : {f1_fake:.4f}")
    print(f"  F1-rel    : {f1_reliable:.4f}")
    print(f"  Macro F1  : {macro_f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  Confusion :\n{cm}")
    print(f"\n{report}")

    # ── Step 6: Save plots + models ───────────────────────────────────────────
    os.makedirs("Data",   exist_ok=True)
    os.makedirs("Models", exist_ok=True)

    conf_path = "Data/confusion_mlp.png"
    roc_path  = "Data/roc_mlp.png"
    loss_path = "Data/loss_curve_mlp.png"
    vec_path  = "Models/mlp_vectorizer.pkl"
    mlp_path  = "Models/mlp_model.pkl"

    _plot_confusion(cm, conf_path)
    _plot_roc(fpr, tpr, auc, roc_path)
    _plot_loss_curve(mlp, loss_path)

    with open(vec_path, "wb") as f:
        pickle.dump(vec, f)
    with open(mlp_path, "wb") as f:
        pickle.dump(mlp, f)
    print(f"  Models saved → {vec_path}, {mlp_path}")

    # ── Step 7: Comparison table ──────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  COMPARISON vs other models")
    print("─" * 60)
    print(f"  {'Model':<30} {'Macro F1':>10} {'AUC':>10}")
    print(f"  {'─'*30} {'─'*10} {'─'*10}")
    print(f"  {'BoW + LR (Task_2)':<30} {'0.9100':>10}  {'0.9759':>9}")
    print(f"  {'TF-IDF + SVM (Task_3)':<30} {'?':>10}  {'?':>10}")
    print(f"  {'MLP Neural Net (Task_3b)':<30} {macro_f1:>10.4f}  {auc:>10.4f}")
    print("─" * 60)

    # ── Step 8: Log experiment ────────────────────────────────────────────────
    total_time = time.time() - total_start
    metrics = {
        "accuracy":     round(acc,        4),
        "macro_f1":     round(macro_f1,   4),
        "f1_fake":      round(f1_fake,    4),
        "f1_reliable":  round(f1_reliable,4),
        "roc_auc":      round(auc,        4),
        "train_time_s": round(train_time, 1),
        "epochs":       mlp.n_iter_,
        "early_stopped":converged,
        "final_loss":   round(mlp.loss_,  6),
        "vocab_actual": X_train.shape[1],
    }
    params = {
        **TFIDF_CONFIG,
        **MLP_CONFIG,
        "model":              "MLPClassifier",
        "ngram_range":        str(TFIDF_CONFIG["ngram_range"]),
        "hidden_layer_sizes": str(MLP_CONFIG["hidden_layer_sizes"]),
    }

    log_experiment(
        tag     = "mlp_adv",
        params  = params,
        metrics = metrics,
        files   = [conf_path, roc_path, loss_path, vec_path, mlp_path],
    )

    print(f"\n[Task 3b] Done in {total_time / 60:.1f} min.")
    return metrics


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_mlp_model()
