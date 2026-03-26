"""
Task_2.py — Part 2: Simple Logistic Regression Model

Task 2 — Binary bag-of-words logistic regression trained on train.parquet,
          evaluated on val.parquet.
Task 3 — Re-run with metadata features (domain + title) to quantify the
          cheater-feature effect.

Can be run standalone (uses DEFAULT_CONFIG) or driven by run_experiments.py.

Outputs (per run)
-----------------
  Data/confusion_simple.png
  Data/roc_simple.png
  Models/bow_vectorizer.pkl
  Models/lr_simple.pkl
  Experiments/<timestamp>_<tag>/  (via experiment_tracker)

Usage
-----
  python Task_2.py                        # runs DEFAULT_CONFIG
  python run_experiments.py               # runs all 6 presets
"""

import os
import pickle
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scoring"))
from scoring import classification_summary
from experiment_tracker import log_experiment

# ── Paths ──────────────────────────────────────────────────────────────────────
TRAIN_PATH = "Data/splits/train.parquet"
VAL_PATH   = "Data/splits/val.parquet"
LABEL_COL  = "type"
TEXT_COL   = "tokens_stemmed"   # pre-stemmed + stopwords removed by Task_1 pipeline

NEGATIVE_CLASS = "reliable"
DROP_CLASS     = "unknown"

# ── Default config (standalone run) ───────────────────────────────────────────
DEFAULT_CONFIG = {
    "tag":        "liblinear_1k",
    "solver":     "liblinear",
    "max_iter":   1000,
    "C":          1.0,
    "vocab_size": 10_000,
}


# ── Data loading & binarisation ───────────────────────────────────────────────

def load_splits():
    print("[Task 2] Loading splits ...")
    train = pd.read_parquet(TRAIN_PATH)
    val   = pd.read_parquet(VAL_PATH)
    print(f"  train : {len(train):,} rows  |  val : {len(val):,} rows")
    return train, val


def binarise(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df[LABEL_COL] != DROP_CLASS].copy()
    valid = df[LABEL_COL].str.match(r'^[a-z]+$', na=False)
    dropped = (~valid).sum()
    if dropped:
        print(f"  Dropped {dropped} malformed label rows.")
    df = df[valid].copy()
    df["label"] = (df[LABEL_COL] != NEGATIVE_CLASS).astype(int)
    neg = (df["label"] == 0).sum()
    pos = (df["label"] == 1).sum()
    print(f"  {neg:,} reliable (0)  |  {pos:,} fake (1)  |  ratio 1:{pos/neg:.1f}")
    return df


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_confusion(cm: np.ndarray, title: str, path: str):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    classes = ["Reliable (0)", "Fake (1)"]
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=classes, yticklabels=classes,
           xlabel="Predicted label", ylabel="True label",
           title=title)
    total = cm.sum()
    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / total * 100
            ax.text(j, i, f"{cm[i, j]:,}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


def plot_roc(fpr, tpr, auc: float, path: str):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#4C72B0", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC Curve — Logistic Regression")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


# ── Core: train + evaluate one preset ─────────────────────────────────────────

def run_preset(config: dict,
               train: pd.DataFrame | None = None,
               val:   pd.DataFrame | None = None) -> dict:
    """
    Train and evaluate one logistic regression preset.

    Parameters
    ----------
    config : dict with keys: tag, solver, max_iter, C, vocab_size
    train  : pre-loaded + binarised train DataFrame (loaded if None)
    val    : pre-loaded + binarised val   DataFrame (loaded if None)

    Returns
    -------
    metrics dict suitable for experiment_tracker.log_experiment
    """
    tag        = config["tag"]
    solver     = config["solver"]
    max_iter   = config["max_iter"]
    C          = config["C"]
    vocab_size = config.get("vocab_size", 10_000)

    print(f"\n{'═'*60}")
    print(f"  Preset: {tag}  |  solver={solver}  max_iter={max_iter}  C={C}")
    print(f"{'═'*60}")

    # Load data if not passed in
    if train is None or val is None:
        train_raw, val_raw = load_splits()
        print("\n[Task 2] Binarising labels ...")
        train = binarise(train_raw)
        val   = binarise(val_raw)

    y_train = train["label"].values
    y_val   = val["label"].values

    # ── Vectorise ─────────────────────────────────────────────────────────────
    print(f"\n[{tag}] Fitting CountVectorizer (vocab={vocab_size:,}) ...")
    vec = CountVectorizer(
        max_features=vocab_size,
        binary=True,
        token_pattern=r"(?u)\b\w+\b",
        stop_words=None,        # stopwords already removed by Task_1 SnowballStemmer pipeline
    )
    X_train = vec.fit_transform(train[TEXT_COL].fillna(""))
    X_val   = vec.transform(val[TEXT_COL].fillna(""))
    print(f"  X_train : {X_train.shape}  |  X_val : {X_val.shape}")

    # ── Train ─────────────────────────────────────────────────────────────────
    print(f"[{tag}] Training LogisticRegression ...")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf = LogisticRegression(
            C=C,
            solver=solver,
            max_iter=max_iter,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(X_train, y_train)

    converged = not any("ConvergenceWarning" in str(w.category) for w in caught)
    if not converged:
        print(f"  WARNING: did not converge at max_iter={max_iter}")
    else:
        print(f"  Converged cleanly.")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred  = clf.predict(X_val)
    y_score = clf.predict_proba(X_val)[:, 1] \
              if hasattr(clf, "predict_proba") \
              else None

    m = classification_summary(y_val, y_pred,
                               y_score=y_score if y_score is not None else None)

    print(f"\n  Accuracy  : {m.accuracy:.4f}")
    print(f"  Precision : {m.precision:.4f}")
    print(f"  Recall    : {m.recall:.4f}")
    print(f"  F1 (fake) : {m.f1:.4f}")
    if m.roc_auc:
        print(f"  ROC-AUC   : {m.roc_auc:.4f}")
    print(f"  Confusion :\n{m.confusion_matrix}")
    print()
    print(classification_report(y_val, y_pred,
                                target_names=["Reliable (0)", "Fake (1)"]))

    # Top tokens
    coefs   = clf.coef_[0]
    vocab   = vec.get_feature_names_out()
    top_pos = np.argsort(coefs)[-10:][::-1]
    top_neg = np.argsort(coefs)[:10]
    print("  Top 10 → FAKE :", [(vocab[i], round(coefs[i], 3)) for i in top_pos])
    print("  Top 10 → RELI :", [(vocab[i], round(coefs[i], 3)) for i in top_neg])

    # ── Save plots + models ───────────────────────────────────────────────────
    os.makedirs("Data", exist_ok=True)
    os.makedirs("Models", exist_ok=True)

    conf_path = "Data/confusion_simple.png"
    roc_path  = "Data/roc_simple.png"
    vec_path  = "Models/bow_vectorizer.pkl"
    clf_path  = "Models/lr_simple.pkl"

    plot_confusion(m.confusion_matrix, f"Confusion — {tag}", conf_path)
    if m.roc_curve:
        fpr, tpr, _ = m.roc_curve
        plot_roc(fpr, tpr, m.roc_auc, roc_path)

    with open(vec_path, "wb") as f:
        pickle.dump(vec, f)
    with open(clf_path, "wb") as f:
        pickle.dump(clf, f)

    # ── Build metrics dict for tracker ────────────────────────────────────────
    from sklearn.metrics import f1_score
    f1_rel  = f1_score(y_val, y_pred, pos_label=0, zero_division=0)
    f1_fake = round(m.f1, 4)
    macro   = round((f1_fake + f1_rel) / 2, 4)

    metrics_dict = {
        "macro_f1":     macro,                    # headline metric for tables
        "accuracy":     round(m.accuracy,  4),
        "roc_auc":      round(m.roc_auc,   4) if m.roc_auc else None,
        "converged":    converged,
        # stored in metrics.json but excluded from summary tables
        "f1_fake":      f1_fake,
        "f1_reliable":  round(f1_rel, 4),
    }

    output_files = [conf_path, vec_path, clf_path]
    if m.roc_curve:
        output_files.append(roc_path)

    log_experiment(
        tag     = tag,
        params  = {k: config[k] for k in
                   ["solver", "max_iter", "C", "vocab_size"]},
        metrics = metrics_dict,
        files   = output_files,
    )

    return metrics_dict


# ── Task 3 — title proxy metadata experiment ──────────────────────────────────

def run_title_experiment(train: pd.DataFrame, val: pd.DataFrame,
                         vec: CountVectorizer, baseline_f1: float):
    print(f"\n{'═'*60}")
    print("  Task 3 — Title Proxy Metadata Experiment")
    print(f"{'═'*60}")

    def headline(s):
        return " ".join(str(s).split()[:20]) if pd.notna(s) else ""

    X_tr_text  = vec.transform(train[TEXT_COL].fillna(""))
    X_v_text   = vec.transform(val[TEXT_COL].fillna(""))
    X_tr_title = vec.transform(train[TEXT_COL].apply(headline))
    X_v_title  = vec.transform(val[TEXT_COL].apply(headline))

    clf = LogisticRegression(C=1.0, solver="liblinear", max_iter=1000,
                             class_weight="balanced", random_state=42)
    clf.fit(hstack([X_tr_text, X_tr_title]), train["label"].values)
    y_pred = clf.predict(hstack([X_v_text, X_v_title]))
    m = classification_summary(val["label"].values, y_pred)

    delta = m.f1 - baseline_f1
    print(f"\n  Baseline F1 (text only) : {baseline_f1:.4f}")
    print(f"  + Title proxy       F1  : {m.f1:.4f}  (Δ {delta:+.4f})")
    print("\n  NOTE: domain column not in splits — domain experiment skipped.")
    print("        Add 'domain' to patch_cleaned.py to enable it.")
    return delta


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train_raw, val_raw = load_splits()

    print("\n[Task 2] Binarising labels ...")
    train = binarise(train_raw)
    val   = binarise(val_raw)

    metrics = run_preset(DEFAULT_CONFIG, train=train, val=val)

    # Reload vectoriser for Task 3
    with open("Models/bow_vectorizer.pkl", "rb") as f:
        vec = pickle.load(f)

    run_title_experiment(train, val, vec, baseline_f1=metrics["f1_fake"])
