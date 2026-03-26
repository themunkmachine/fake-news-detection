#!/usr/bin/env python3
"""
Task_5c — Evaluate Extension Models on Locked Test Set + LIAR
==============================================================
Evaluates the two extension models on the locked FNC test set and LIAR
cross-domain dataset, mirroring Task_4's evaluation protocol exactly.

Models evaluated
----------------
(D) Word+Char Combined LR  — Task_5a: word TF-IDF + char(3,5) hstacked → LR(saga)
(E) Hierarchical Stage 1   — Task_5b: TF-IDF → LR binary (reliable vs fake)

Inputs (already saved by Task_5a / Task_5b)
-------------------------------------------
  Models/tfidf_vectorizer.pkl   — word TF-IDF (Task_3, shared)
  Models/char_vectorizer.pkl    — char(3,5) TF-IDF (Task_5a)
  Models/combined_svm.pkl       — LR(saga) on word+char 150k features
  Models/h_stage1_vec.pkl       — TF-IDF 50k (Task_5b Stage 1)
  Models/h_stage1_clf.pkl       — LR binary Stage 1

Test data (already opened by Task_4 — test lock no longer applies)
-------------------------------------------------------------------
  Data/splits/test.parquet
  Data/liar/test.tsv

Outputs
-------
  Data/confusion_test_combined.png
  Data/confusion_test_hierarchical.png
  Data/confusion_liar_combined.png
  Data/confusion_liar_hierarchical.png
  Experiments/task5c_extensions_YYYY-MM-DD.txt
"""

import os
import sys
import pickle
import types
import datetime
import warnings

# ── numpy 1.x / 2.x pickle compatibility (same fix as Task_4) ─────────────────
import numpy as _np
for _attr in dir(_np):
    _sub = getattr(_np, _attr)
    if isinstance(_sub, types.ModuleType):
        sys.modules.setdefault(f"numpy._core.{_attr}", _sub)
del _np

class _Compat2xUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        module = module.replace("numpy._core", "numpy.core")
        return super().find_class(module, name)

def _compat_load(f):
    return _Compat2xUnpickler(f).load()

# ── Standard imports ───────────────────────────────────────────────────────────
from nltk.corpus import stopwords as _nltk_sw
from nltk.stem import SnowballStemmer as _SnowballStemmer

_STEMMER   = _SnowballStemmer("english")
_STOPWORDS = frozenset(_nltk_sw.words("english"))

def _stem_text(text: str) -> str:
    return " ".join(
        _STEMMER.stem(tok)
        for tok in str(text).split()
        if tok and tok not in _STOPWORDS
    )

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, roc_auc_score,
)
from experiment_tracker import log_experiment

# ── Leakage guard (same as Task_4) ────────────────────────────────────────────
class FrozenVectorizer:
    def __init__(self, vec):
        if not hasattr(vec, "vocabulary_"):
            raise ValueError("FrozenVectorizer: vectorizer not fitted.")
        self._vec = vec
    def fit(self, *_, **__):
        raise RuntimeError("LEAKAGE GUARD: .fit() blocked on FrozenVectorizer.")
    def fit_transform(self, *_, **__):
        raise RuntimeError("LEAKAGE GUARD: .fit_transform() blocked.")
    def transform(self, X):
        return self._vec.transform(X)
    def __getattr__(self, name):
        return getattr(self._vec, name)

# ── Paths ──────────────────────────────────────────────────────────────────────
TEST_PATH         = "Data/splits/test.parquet"
LIAR_PATH         = "Data/liar/test.tsv"

WORD_VEC_PATH     = "Models/tfidf_vectorizer.pkl"   # shared Task_3 word TF-IDF
CHAR_VEC_PATH     = "Models/char_vectorizer.pkl"    # Task_5a char TF-IDF
COMBINED_PATH     = "Models/combined_svm.pkl"       # Task_5a LR(saga) combined

H_VEC_PATH        = "Models/h_stage1_vec.pkl"       # Task_5b Stage-1 TF-IDF
H_CLF_PATH        = "Models/h_stage1_clf.pkl"       # Task_5b Stage-1 LR

TEXT_COL          = "tokens_stemmed"
LABEL_COL         = "type"
NEGATIVE_CLASS    = "reliable"
DROP_CLASS        = "unknown"

LIAR_RELIABLE = {"true", "mostly-true"}
LIAR_FAKE     = {"half-true", "barely-true", "false", "pants-fire"}

TODAY = datetime.date.today().isoformat()
LOG_PATH = f"Experiments/task5c_extensions_{TODAY}.txt"

# ── Logging ────────────────────────────────────────────────────────────────────
_log_lines = []
def _log(msg=""):
    print(msg)
    _log_lines.append(msg)

def _flush_log():
    os.makedirs("Experiments", exist_ok=True)
    with open(LOG_PATH, "w") as f:
        f.write("\n".join(_log_lines) + "\n")

def _progress(msg):
    _log(f"[Task 5c] {msg}")

W = "══════════════════════════════════════════════════════════════════════"

# ── Helpers ────────────────────────────────────────────────────────────────────
def _binarise_fnc(df):
    df = df[df[LABEL_COL] != DROP_CLASS].copy()
    df["label"] = (df[LABEL_COL] != NEGATIVE_CLASS).astype(int)
    return df

def _load_liar():
    if not os.path.exists(LIAR_PATH):
        _log(f"  WARNING: LIAR not found at {LIAR_PATH}")
        return None
    cols = ["id","label_raw","content","subject","speaker","job",
            "state","party","barely_true","false_c","half_true",
            "mostly_true","pants_fire","context"]
    df = pd.read_csv(LIAR_PATH, sep="\t", header=None, names=cols)
    df = df[df["label_raw"].isin(LIAR_RELIABLE | LIAR_FAKE)].copy()
    df["label"] = df["label_raw"].apply(
        lambda x: 0 if x in LIAR_RELIABLE else 1
    )
    df[TEXT_COL] = df["content"].apply(_stem_text)
    return df

def _plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4, 3.2))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Reliable","Fake"], color="white", fontsize=9)
    ax.set_yticklabels(["Reliable","Fake"], color="white", fontsize=9)
    ax.set_xlabel("Predicted", color="#94a3b8", fontsize=9)
    ax.set_ylabel("True",      color="#94a3b8", fontsize=9)
    ax.set_title(title, color="white", fontsize=10, pad=8)
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            pct = 100 * cm[i,j] / total if total else 0
            ax.text(j, i, f"{cm[i,j]:,}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i,j] < cm.max()/2 else "black",
                    fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

def _evaluate(name, X, y_true, clf, title, png_path):
    """Run predict + metrics + plot. Returns metrics dict."""
    y_pred  = clf.predict(X)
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

    _log(f"\n  ── {name} ──")
    _log(classification_report(y_true, y_pred,
                               target_names=["Reliable (0)", "Fake (1)"]))

    cm = confusion_matrix(y_true, y_pred)
    _plot_confusion(cm, title, png_path)
    _log(f"  Saved → {png_path}")

    macro = f1_score(y_true, y_pred, average="macro")
    f1f   = f1_score(y_true, y_pred, pos_label=1, average="binary")
    f1r   = f1_score(y_true, y_pred, pos_label=0, average="binary")
    auc   = roc_auc_score(y_true, y_score) if y_score is not None else None

    auc_s = f"{auc:.4f}" if auc else "  n/a"
    _log(f"  {name:<40} macro={macro:.4f}  F1-fake={f1f:.4f}  F1-rel={f1r:.4f}  AUC={auc_s}")

    return dict(name=name, macro_f1=macro, f1_fake=f1f, f1_rel=f1r, auc=auc)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    _log(W)
    _log("  Task 5c — Evaluate Extension Models (Test Set + LIAR)")
    _log("  (D) Word+Char Combined LR  |  (E) Hierarchical Stage-1 LR")
    _log(W)

    # ── Load FNC test set ──────────────────────────────────────────────────────
    _progress("Loading locked test set …")
    test_df = pd.read_parquet(TEST_PATH)
    test_df = _binarise_fnc(test_df)
    test_df = test_df.dropna(subset=[TEXT_COL])
    y_test  = test_df["label"].values
    X_text_test = test_df[TEXT_COL].tolist()
    _log(f"  Test: {len(test_df):,} rows  reliable={( y_test==0).sum():,}  fake={(y_test==1).sum():,}")

    # ── Load models ────────────────────────────────────────────────────────────
    _progress("Loading models …")

    with open(WORD_VEC_PATH, "rb") as f: word_vec_raw = _compat_load(f)
    with open(CHAR_VEC_PATH, "rb") as f: char_vec_raw = _compat_load(f)
    with open(COMBINED_PATH, "rb") as f: combined_lr  = _compat_load(f)
    with open(H_VEC_PATH,    "rb") as f: h_vec_raw    = _compat_load(f)
    with open(H_CLF_PATH,    "rb") as f: h_clf        = _compat_load(f)

    word_vec = FrozenVectorizer(word_vec_raw)
    char_vec = FrozenVectorizer(char_vec_raw)
    h_vec    = FrozenVectorizer(h_vec_raw)
    _log("  Vectorizers frozen — vocabulary cannot update from test/LIAR data.")

    # ── Transform FNC test ─────────────────────────────────────────────────────
    _progress("Transforming FNC test set …")
    X_word_test = word_vec.transform(X_text_test)
    X_char_test = char_vec.transform(X_text_test)
    X_comb_test = scipy.sparse.hstack([X_word_test, X_char_test], format="csr")
    X_hier_test = h_vec.transform(X_text_test)
    _log(f"  Combined shape : {X_comb_test.shape}")
    _log(f"  Hierarchical shape: {X_hier_test.shape}")

    # ── FNC Test evaluation ────────────────────────────────────────────────────
    _log(f"\n{W}")
    _log("  FNC TEST SET EVALUATION")
    _log(W)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_comb_fnc = _evaluate(
            "(D) Word+Char Combined LR",
            X_comb_test, y_test, combined_lr,
            "Combined LR — FNC test",
            "Data/confusion_test_combined.png",
        )
        r_hier_fnc = _evaluate(
            "(E) Hierarchical Stage-1 LR",
            X_hier_test, y_test, h_clf,
            "Hierarchical Stage-1 — FNC test",
            "Data/confusion_test_hierarchical.png",
        )

    # ── Load LIAR ──────────────────────────────────────────────────────────────
    _log(f"\n{W}")
    _log("  LIAR CROSS-DOMAIN EVALUATION (no retraining)")
    _log(W)

    liar_df = _load_liar()
    r_comb_liar = None
    r_hier_liar = None

    if liar_df is not None:
        y_liar       = liar_df["label"].values
        X_text_liar  = liar_df[TEXT_COL].tolist()
        _log(f"  LIAR: {len(liar_df):,} rows  reliable={(y_liar==0).sum():,}  fake={(y_liar==1).sum():,}")

        X_word_liar = word_vec.transform(X_text_liar)
        X_char_liar = char_vec.transform(X_text_liar)
        X_comb_liar = scipy.sparse.hstack([X_word_liar, X_char_liar], format="csr")
        X_hier_liar = h_vec.transform(X_text_liar)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_comb_liar = _evaluate(
                "(D) Word+Char Combined LR — LIAR",
                X_comb_liar, y_liar, combined_lr,
                "Combined LR — LIAR",
                "Data/confusion_liar_combined.png",
            )
            r_hier_liar = _evaluate(
                "(E) Hierarchical Stage-1 — LIAR",
                X_hier_liar, y_liar, h_clf,
                "Hierarchical Stage-1 — LIAR",
                "Data/confusion_liar_hierarchical.png",
            )
    else:
        _log("  Skipping LIAR — file not found.")

    # ── Summary ────────────────────────────────────────────────────────────────
    _log(f"\n{W}")
    _log("  SUMMARY — EXTENSION MODELS")
    _log(W)
    _log(f"  {'Model':<40} {'Dataset':<12} {'MacroF1':>8}  {'AUC':>7}  {'LIAR Gap':>9}")
    _log("  " + "─" * 82)

    def _gap(fnc, liar):
        if liar is None: return "    n/a"
        return f"{liar['macro_f1'] - fnc['macro_f1']:+.4f}"

    _log(f"  {'(D) Word+Char Combined LR':<40} {'FNC test':<12} {r_comb_fnc['macro_f1']:>8.4f}  "
         f"{r_comb_fnc['auc'] or 0:>7.4f}  {_gap(r_comb_fnc, r_comb_liar):>9}")
    if r_comb_liar:
        _log(f"  {'(D) Word+Char Combined LR':<40} {'LIAR':<12} {r_comb_liar['macro_f1']:>8.4f}  "
             f"{r_comb_liar['auc'] or 0:>7.4f}")

    _log(f"  {'(E) Hierarchical Stage-1 LR':<40} {'FNC test':<12} {r_hier_fnc['macro_f1']:>8.4f}  "
         f"{r_hier_fnc['auc'] or 0:>7.4f}  {_gap(r_hier_fnc, r_hier_liar):>9}")
    if r_hier_liar:
        _log(f"  {'(E) Hierarchical Stage-1 LR':<40} {'LIAR':<12} {r_hier_liar['macro_f1']:>8.4f}  "
             f"{r_hier_liar['auc'] or 0:>7.4f}")

    # ── Log to experiment tracker ──────────────────────────────────────────────
    metrics = {
        "combined_fnc_macro_f1":  r_comb_fnc["macro_f1"],
        "combined_fnc_auc":       r_comb_fnc["auc"],
        "combined_liar_macro_f1": r_comb_liar["macro_f1"] if r_comb_liar else None,
        "combined_domain_gap":    (r_comb_liar["macro_f1"] - r_comb_fnc["macro_f1"]) if r_comb_liar else None,
        "hier_fnc_macro_f1":      r_hier_fnc["macro_f1"],
        "hier_fnc_auc":           r_hier_fnc["auc"],
        "hier_liar_macro_f1":     r_hier_liar["macro_f1"] if r_hier_liar else None,
        "hier_domain_gap":        (r_hier_liar["macro_f1"] - r_hier_fnc["macro_f1"]) if r_hier_liar else None,
    }
    params = {
        "combined_features": "word_50k + char_100k",
        "combined_model":    "LR(saga) C=1.0",
        "hier_features":     "tfidf_50k_bigrams",
        "hier_model":        "LR Stage-1 binary",
    }
    log_experiment("task5c_extensions", params, metrics)

    _flush_log()
    _log(f"\n  Log → {LOG_PATH}")
    _log("[Task 5c] Done.")


if __name__ == "__main__":
    main()
