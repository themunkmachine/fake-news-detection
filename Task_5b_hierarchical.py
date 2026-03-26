"""
Task_5b_hierarchical.py — Hierarchical Two-Stage Classifier

Purpose
-------
The current binary model collapses 10 semantically different label types
(bias, clickbait, conspiracy, fake, hate, junksci, political, rumor, satire,
unreliable) into one positive class. This internal heterogeneity degrades the
decision boundary: a satirical article and a conspiracy article share a label
but not a vocabulary pattern.

This module implements a two-stage hierarchical classifier:

  Stage 1 — Real vs. Not-Real
    · reliable → 0
    · everything else → 1
    · Same task as the current pipeline (binary)

  Stage 2 — Fake Subtype Classification (multi-class)
    · Only on articles predicted as fake by Stage 1
    · 4 broad groups:
        credibility: fake, unreliable, rumor, junksci      (class A)
        style:       clickbait, satire                     (class B)
        ideology:    bias, political, hate                  (class C)
        fringe:      conspiracy                             (class D)

Motivation
----------
· Better interpretability: "This is fake (credibility issue)" vs
  "This is fake (ideological bias)" gives actionable feedback
· Potential F1 improvement: each subtype has distinct vocabulary patterns
  (satire = formal mockery, clickbait = sensationalist verbs, conspiracy = named
  entities + hedging)
· Reduces label noise: political ≠ false — a two-stage model can decline
  to predict subtype when Stage 1 confidence is low

Decision tree reference
-----------------------
  Decision Tree → Binarisation (decision point) → OPTIONAL: Hierarchical Labelling
  "Stage 1: real/fake · Stage 2: fake subtype (bias·satire·conspiracy·clickbait)"

Architecture
------------
  Stage 1: TF-IDF (50k bigrams) + LogisticRegression (same as Task_2 baseline)
  Stage 2: TF-IDF (same frozen vocab) + LogisticRegression (multi-class)
           Only trained on rows where true label ≠ reliable

Inputs
------
  Data/splits/train.parquet    — all labels preserved (not binarised)
  Data/splits/val.parquet      — for evaluation of both stages

Outputs
-------
  Models/h_stage1_vec.pkl      — Stage 1 TF-IDF vectorizer
  Models/h_stage1_clf.pkl      — Stage 1 binary classifier
  Models/h_stage2_clf.pkl      — Stage 2 subtype classifier (same vectorizer)
  Data/confusion_h_stage1.png  — Stage 1 confusion matrix
  Data/confusion_h_stage2.png  — Stage 2 subtype confusion matrix
  Data/confusion_h_combined.png — Combined pipeline confusion matrix
  Experiments/task5b_hierarchical_<date>.txt — run log

Usage
-----
  python Task_5b_hierarchical.py
  # ~5-10 min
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    accuracy_score,
)

from experiment_tracker import log_experiment

# ── Paths ──────────────────────────────────────────────────────────────────────
TRAIN_PATH = "Data/splits/train.parquet"
VAL_PATH   = "Data/splits/val.parquet"
TEXT_COL   = "tokens_stemmed"
LABEL_COL  = "type"
DROP_CLASS = "unknown"

os.makedirs("Models",      exist_ok=True)
os.makedirs("Data",        exist_ok=True)
os.makedirs("Experiments", exist_ok=True)

# ── Label groupings ────────────────────────────────────────────────────────────
# Stage 1: binary — reliable=0, all others=1
RELIABLE_LABEL = "reliable"

# Stage 2: 4 subtype groups for fake articles
SUBTYPE_MAP = {
    # A — credibility failures (fabricated / unreliable / unverified)
    "fake":        "A_credibility",
    "unreliable":  "A_credibility",
    "rumor":       "A_credibility",
    "junksci":     "A_credibility",
    # B — stylistic deception (clickbait / satirical framing)
    "clickbait":   "B_style",
    "satire":      "B_style",
    # C — ideological content (not necessarily false, but slanted)
    "bias":        "C_ideology",
    "political":   "C_ideology",
    "hate":        "C_ideology",
    # D — fringe / conspiratorial
    "conspiracy":  "D_fringe",
}
SUBTYPE_LABELS = ["A_credibility", "B_style", "C_ideology", "D_fringe"]

# ── Vectoriser config ──────────────────────────────────────────────────────────
TFIDF_CONFIG = dict(
    analyzer     = "word",
    ngram_range  = (1, 2),
    max_features = 50_000,
    sublinear_tf = True,
    min_df       = 5,
    max_df       = 0.95,
    norm         = "l2",
)

LR_CONFIG = dict(
    solver       = "liblinear",
    C            = 1.0,
    class_weight = "balanced",
    max_iter     = 1_000,
    random_state = 42,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _progress(msg: str) -> None:
    print(f"[Task 5b] {msg}", flush=True)


def _clean_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Drop malformed labels and unknown class. Keep all valid type strings."""
    valid = df[LABEL_COL].astype(str).str.match(r"^[a-z]+$", na=False)
    df = df[valid].copy()
    df = df[df[LABEL_COL] != DROP_CLASS].copy()
    return df.reset_index(drop=True)


def _plot_confusion(cm: np.ndarray, classes: list, title: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(max(5, len(classes)*1.6), max(4, len(classes)*1.4)))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)),
           xticklabels=classes, yticklabels=classes,
           xlabel="Predicted", ylabel="True", title=title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    thresh = cm.max() / 2.0
    for i in range(len(classes)):
        for j in range(len(classes)):
            pct = cm[i,j] / cm.sum() * 100
            ax.text(j, i, f"{cm[i,j]:,}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i,j] > thresh else "black",
                    fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    _progress(f"Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# ── MAIN ──────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    t0 = time()
    run_date = date.today().isoformat()

    print("═" * 70)
    print("  Task 5b — Hierarchical Two-Stage Classifier")
    print("  Stage 1: reliable vs fake  |  Stage 2: fake subtype (4 groups)")
    print("═" * 70)

    # ── Step 1: Load + clean ───────────────────────────────────────────────────
    _progress("Loading train / val …")
    train = _clean_labels(pd.read_parquet(TRAIN_PATH))
    val   = _clean_labels(pd.read_parquet(VAL_PATH))

    print(f"  Train rows: {len(train):,}  Val rows: {len(val):,}")
    print(f"  Train label dist:\n{train[LABEL_COL].value_counts().to_string()}")

    X_train_text = train[TEXT_COL].fillna("").astype(str)
    X_val_text   = val[TEXT_COL].fillna("").astype(str)

    # Stage 1 binary labels
    y_train_s1 = (train[LABEL_COL] != RELIABLE_LABEL).astype(int).values
    y_val_s1   = (val[LABEL_COL]   != RELIABLE_LABEL).astype(int).values

    # ── Step 2: Fit shared TF-IDF vectorizer on training text ─────────────────
    print("\n" + "═" * 70)
    print("  Fitting shared TF-IDF vectorizer (50k bigrams) …")
    print("═" * 70)

    t_vec = time()
    vec = TfidfVectorizer(**TFIDF_CONFIG)
    X_train_tfidf = vec.fit_transform(X_train_text)
    X_val_tfidf   = vec.transform(X_val_text)
    _progress(f"Vectorised — {time()-t_vec:.0f}s  shape={X_train_tfidf.shape}")

    with open("Models/h_stage1_vec.pkl", "wb") as f:
        pickle.dump(vec, f)

    # ── Step 3: Stage 1 — binary reliable vs. fake ────────────────────────────
    print("\n" + "═" * 70)
    print("  STAGE 1 — Binary: reliable=0  fake=1")
    print("═" * 70)

    t_s1 = time()
    s1_clf = LogisticRegression(**LR_CONFIG)
    s1_clf.fit(X_train_tfidf, y_train_s1)
    _progress(f"Stage 1 trained — {time()-t_s1:.0f}s")

    with open("Models/h_stage1_clf.pkl", "wb") as f:
        pickle.dump(s1_clf, f)

    y_val_pred_s1 = s1_clf.predict(X_val_tfidf)
    f1_fake_s1    = f1_score(y_val_s1, y_val_pred_s1, pos_label=1, zero_division=0)
    f1_rel_s1     = f1_score(y_val_s1, y_val_pred_s1, pos_label=0, zero_division=0)
    macro_s1      = f1_score(y_val_s1, y_val_pred_s1, average="macro", zero_division=0)

    try:
        y_score_s1 = s1_clf.predict_proba(X_val_tfidf)[:, 1]
        auc_s1     = roc_auc_score(y_val_s1, y_score_s1)
    except Exception:
        auc_s1 = float("nan")

    print(classification_report(y_val_s1, y_val_pred_s1,
          target_names=["Reliable", "Fake"], zero_division=0))
    print(f"  Stage 1 — macro F1={macro_s1:.4f}  F1-fake={f1_fake_s1:.4f}  "
          f"F1-rel={f1_rel_s1:.4f}  AUC={auc_s1:.4f}")

    cm_s1 = confusion_matrix(y_val_s1, y_val_pred_s1)
    _plot_confusion(cm_s1, ["Reliable", "Fake"],
                    "Stage 1 — reliable vs. fake (val)", "Data/confusion_h_stage1.png")

    # ── Step 4: Stage 2 — subtype classification ──────────────────────────────
    print("\n" + "═" * 70)
    print("  STAGE 2 — Fake Subtype: 4 groups")
    for grp, members in [
        ("A_credibility", "fake, unreliable, rumor, junksci"),
        ("B_style",       "clickbait, satire"),
        ("C_ideology",    "bias, political, hate"),
        ("D_fringe",      "conspiracy"),
    ]:
        print(f"    {grp:<18} ← {members}")
    print("═" * 70)

    # Filter training data to non-reliable rows only
    train_fake_mask = train[LABEL_COL] != RELIABLE_LABEL
    train_fake      = train[train_fake_mask].copy()
    train_fake["subtype"] = train_fake[LABEL_COL].map(SUBTYPE_MAP)
    # Drop rows where label has no subtype mapping (shouldn't happen but safety)
    train_fake = train_fake.dropna(subset=["subtype"])

    print(f"  Stage 2 train rows: {len(train_fake):,}")
    print(f"  Subtype dist:\n{train_fake['subtype'].value_counts().to_string()}")

    X_train_s2_text = train_fake[TEXT_COL].fillna("").astype(str)
    y_train_s2      = train_fake["subtype"].values
    X_train_s2      = vec.transform(X_train_s2_text)   # same frozen vocab

    t_s2 = time()
    s2_clf = LogisticRegression(
        solver="liblinear", C=1.0, class_weight="balanced",
        max_iter=1_000, random_state=42,
        multi_class="ovr",
    )
    s2_clf.fit(X_train_s2, y_train_s2)
    _progress(f"Stage 2 trained — {time()-t_s2:.0f}s")

    with open("Models/h_stage2_clf.pkl", "wb") as f:
        pickle.dump(s2_clf, f)

    # Evaluate Stage 2 on val rows that are truly fake
    val_fake_mask = val[LABEL_COL] != RELIABLE_LABEL
    val_fake      = val[val_fake_mask].copy()
    val_fake["subtype"] = val_fake[LABEL_COL].map(SUBTYPE_MAP)
    val_fake = val_fake.dropna(subset=["subtype"])

    X_val_s2 = vec.transform(val_fake[TEXT_COL].fillna("").astype(str))
    y_val_s2  = val_fake["subtype"].values
    y_pred_s2 = s2_clf.predict(X_val_s2)

    macro_s2 = f1_score(y_val_s2, y_pred_s2, average="macro", zero_division=0)
    print(f"\n  Stage 2 val rows: {len(val_fake):,}")
    print(classification_report(y_val_s2, y_pred_s2,
          target_names=sorted(set(y_val_s2)), zero_division=0))
    print(f"  Stage 2 — macro F1={macro_s2:.4f}")

    cm_s2 = confusion_matrix(y_val_s2, y_pred_s2, labels=SUBTYPE_LABELS)
    _plot_confusion(cm_s2, SUBTYPE_LABELS,
                    "Stage 2 — subtype (val, fake articles only)",
                    "Data/confusion_h_stage2.png")

    # ── Step 5: Combined pipeline evaluation ──────────────────────────────────
    print("\n" + "═" * 70)
    print("  COMBINED PIPELINE — Stage1 → Stage2 → binary collapse")
    print("═" * 70)

    # Run Stage 1 on full val, then Stage 2 on predicted-fake rows
    # Final output: reliable=0, fake=1 (same as current binary, for comparison)
    y_final = y_val_pred_s1.copy()  # start with Stage 1 predictions
    # For articles predicted fake by Stage 1, run Stage 2 subtype
    # (subtype doesn't change the binary output — just demonstrates the pipeline)
    fake_pred_idx = np.where(y_val_pred_s1 == 1)[0]
    if len(fake_pred_idx) > 0:
        X_fake_pred = X_val_tfidf[fake_pred_idx]
        subtypes = s2_clf.predict(X_fake_pred)
        print(f"  Stage 2 subtype distribution on Stage-1 predicted fakes "
              f"({len(fake_pred_idx):,} rows):")
        unique, counts = np.unique(subtypes, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"    {u}: {c:,} ({c/len(subtypes)*100:.1f}%)")

    # Combined binary accuracy = Stage 1 binary accuracy (subtype doesn't affect it)
    macro_comb = f1_score(y_val_s1, y_final, average="macro", zero_division=0)
    f1_fake_c  = f1_score(y_val_s1, y_final, pos_label=1, zero_division=0)
    f1_rel_c   = f1_score(y_val_s1, y_final, pos_label=0, zero_division=0)

    cm_comb = confusion_matrix(y_val_s1, y_final)
    _plot_confusion(cm_comb, ["Reliable", "Fake"],
                    "Combined Hierarchical Pipeline (val)",
                    "Data/confusion_h_combined.png")

    # ── Step 6: Summary ────────────────────────────────────────────────────────
    total_time = time() - t0
    print("\n" + "═" * 70)
    print("  HIERARCHICAL PIPELINE SUMMARY")
    print("═" * 70)
    print(f"  Stage 1 (real vs fake)    macro F1 = {macro_s1:.4f}  "
          f"F1-fake={f1_fake_s1:.4f}  F1-rel={f1_rel_s1:.4f}")
    print(f"  Stage 2 (subtype, 4-way)  macro F1 = {macro_s2:.4f}")
    print(f"  Combined pipeline         macro F1 = {macro_comb:.4f}  "
          f"F1-fake={f1_fake_c:.4f}  F1-rel={f1_rel_c:.4f}")
    print()
    print("  Interpretation:")
    print("  · Stage 1 binary F1 should be similar to Task_2 (same LR config)")
    print("  · Stage 2 macro F1 < Stage 1 is expected — 4-way split is harder")
    print("  · Low Stage 2 F1 on C_ideology (bias/political) is expected:")
    print("    these labels overlap with reliable content linguistically")
    print(f"\n  Total time: {total_time/60:.1f} min")

    log_experiment(
        tag     = "task5b_hierarchical",
        params  = {"stage1": "LR binary", "stage2": "LR 4-class",
                   "subtypes": 4, "tfidf_features": 50_000},
        metrics = {"stage1_macro_f1": macro_s1, "stage2_macro_f1": macro_s2,
                   "combined_macro_f1": macro_comb},
        files   = ["Data/confusion_h_stage1.png", "Data/confusion_h_stage2.png"],
    )
    print("\n[Task 5b] Done.")


if __name__ == "__main__":
    main()
