"""
Task_4.py — Part 4: Evaluation on Test Set + LIAR Dataset

Purpose
-------
First and only use of the locked test set.
Evaluates five systems side-by-side:
  (A) Majority-class benchmark   — always predicts the dominant class
  (B) Simple model               — BoW + Logistic Regression (Task_2)
  (C) Advanced model             — TF-IDF + LinearSVC (Task_3)
  (D) ComplementNB               — TF-IDF + ComplementNB (Task_2b)
  (E) MLP Neural Net             — TF-IDF + MLPClassifier (Task_3b)

All models (B)–(E) are then re-evaluated on the LIAR dataset without any
retraining, to measure cross-domain generalisation.

Majority-class benchmark (A)
-----------------------------
sklearn DummyClassifier(strategy='most_frequent') is fit on the training
labels and applied to the test set. It always predicts the most frequent
class in training (fake=1, which is 94% of rows). This is the performance
floor — any real model must beat it substantially to justify the added
complexity. Skiena (ch. 2) describes this as the "baseline predictor" that
every supervised model should be compared against.

LIAR dataset label mapping
---------------------------
  true, mostly-true          →  0 (reliable)
  half-true, barely-true,
  false, pants-fire          →  1 (fake)

Inputs
------
  Data/splits/train.parquet       — labels only (for majority benchmark fit)
  Data/splits/test.parquet        — LOCKED — first use here
  Data/liar/test.tsv              — LIAR test split (needs download)
  Models/bow_vectorizer.pkl       — from Task_2
  Models/lr_simple.pkl            — from Task_2
  Models/tfidf_vectorizer.pkl     — from Task_3 (shared by SVM, NB, MLP)
  Models/svm_advanced.pkl         — from Task_3
  Models/svm_calibrated.pkl       — from Task_3 (calibrated for AUC)
  Models/nb_tfidf.pkl             — from Task_2b (ComplementNB, norm=False)
  Models/mlp_tfidf.pkl            — from Task_3b (MLP 512-256-128)

Outputs
-------
  Data/confusion_test_simple.png      — simple model on FNC test
  Data/confusion_test_advanced.png    — advanced model on FNC test
  Data/confusion_test_nb.png          — ComplementNB on FNC test
  Data/confusion_test_mlp.png         — MLP on FNC test
  Data/confusion_liar_simple.png      — simple model on LIAR
  Data/confusion_liar_advanced.png    — advanced model on LIAR
  Data/confusion_liar_nb.png          — ComplementNB on LIAR
  Data/confusion_liar_mlp.png         — MLP on LIAR
  Data/results_table.png              — summary table all models × datasets
  Data/domain_gap_delta.json          — cross-domain F1 drop per model

Usage
-----
  python Task_4.py

  LIAR download (run once):
    mkdir -p Data/liar
    curl -L https://raw.githubusercontent.com/tarbrow/liar-dataset/main/dataset/test.tsv \\
         -o Data/liar/test.tsv
"""

import json
import os
import pickle
import sys
import types
import warnings

# ── NumPy 1.x / 2.x pickle compatibility shim ─────────────────────────────────
# Models saved with numpy 2.x reference numpy._core.*; numpy 1.x has only
# numpy.core.*.  Add aliases before sklearn/scipy are imported so the shim
# doesn't interfere with compiled C extensions that check the real module tree.
import numpy as _np
if not hasattr(_np, "_core"):
    _fake_core = types.ModuleType("numpy._core")
    _fake_core.__dict__.update(_np.core.__dict__)
    sys.modules.setdefault("numpy._core", _fake_core)
    for _attr in dir(_np.core):
        _sub = getattr(_np.core, _attr)
        if isinstance(_sub, types.ModuleType):
            sys.modules.setdefault(f"numpy._core.{_attr}", _sub)
del _np  # clean up module namespace

class _Compat2xUnpickler(pickle.Unpickler):
    """Redirects numpy 2.x internal module paths to numpy 1.x equivalents."""
    def find_class(self, module, name):
        module = module.replace("numpy._core", "numpy.core")
        return super().find_class(module, name)

def _compat_load(f):
    """Load a pickle file with numpy 1.x/2.x cross-version compatibility."""
    return _Compat2xUnpickler(f).load()

# ──────────────────────────────────────────────────────────────────────────────

from preprocessing import stem_text as _stem_text  # single source of truth; fixes missing <TOKEN> guard

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from experiment_tracker import log_experiment


# ══════════════════════════════════════════════════════════════════════════════
# ── LEAKAGE GUARD ─────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

class FrozenVectorizer:
    """
    Wraps a fitted vectorizer and raises immediately if .fit() or
    .fit_transform() is called. Guarantees the vocabulary learned on
    training data cannot be updated by test or LIAR data.

    Only .transform() is permitted — any other fitting call is a hard crash.
    """
    def __init__(self, vec):
        # Verify the vectorizer is already fitted before wrapping
        if not hasattr(vec, "vocabulary_"):
            raise ValueError(
                "FrozenVectorizer: wrapped vectorizer is not fitted. "
                "Load it from a .pkl saved after Task_2/Task_3 training."
            )
        self._vec = vec

    def fit(self, *_, **__):
        raise RuntimeError(
            "LEAKAGE GUARD: .fit() called on a FrozenVectorizer. "
            "Vocabulary must never be re-learned from test or LIAR data."
        )

    def fit_transform(self, *_, **__):
        raise RuntimeError(
            "LEAKAGE GUARD: .fit_transform() called on a FrozenVectorizer. "
            "Vocabulary must never be re-learned from test or LIAR data."
        )

    def transform(self, X):
        return self._vec.transform(X)

    # Delegate all other attribute access to the wrapped vectorizer
    def __getattr__(self, name):
        return getattr(self._vec, name)

# ── Paths ──────────────────────────────────────────────────────────────────────
TRAIN_PATH   = "Data/splits/train.parquet"
TEST_PATH    = "Data/splits/test.parquet"
LIAR_PATH    = "Data/liar/test.tsv"

BOW_VEC_PATH = "Models/bow_vectorizer.pkl"
LR_PATH      = "Models/lr_simple.pkl"
TFIDF_PATH   = "Models/tfidf_vectorizer.pkl"   # shared SVM vectorizer
SVM_PATH     = "Models/svm_advanced.pkl"
CAL_PATH     = "Models/svm_calibrated.pkl"
NB_VEC_PATH  = "Models/nb_vectorizer.pkl"      # NB's own fitted TF-IDF
NB_PATH      = "Models/nb_model.pkl"
MLP_VEC_PATH = "Models/mlp_vectorizer.pkl"     # MLP's own fitted TF-IDF
MLP_PATH     = "Models/mlp_model.pkl"

LABEL_COL      = "type"
TEXT_COL       = "tokens_stemmed"   # pre-stemmed + stopwords removed — matches stemmed_1m.csv
NEGATIVE_CLASS = "reliable"
DROP_CLASS     = "unknown"

# LIAR labels that map to reliable (0) vs fake (1)
LIAR_RELIABLE = {"true", "mostly-true"}
LIAR_FAKE     = {"half-true", "barely-true", "false", "pants-fire"}


# ══════════════════════════════════════════════════════════════════════════════
# ── HELPERS ───────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _progress(msg: str) -> None:
    print(f"[Task 4] {msg}", flush=True)


def _binarise_fnc(df: pd.DataFrame) -> pd.DataFrame:
    """Binarise FakeNewsCorpus labels. reliable=0, everything else=1."""
    valid = df[LABEL_COL].astype(str).str.match(r'^[a-z]+$', na=False)
    df = df[valid].copy()
    dropped = (~valid).sum()
    if dropped:
        print(f"  Dropped {dropped:,} malformed rows.")
    df = df[df[LABEL_COL] != DROP_CLASS].copy()
    df["label"] = (df[LABEL_COL] != NEGATIVE_CLASS).astype(int)
    return df.reset_index(drop=True)


def _load_liar() -> pd.DataFrame | None:
    """Load and binarise the LIAR test split. Returns None if file missing."""
    if not os.path.exists(LIAR_PATH):
        print(f"  WARNING: LIAR file not found at {LIAR_PATH}")
        print("  Run:  mkdir -p Data/liar && curl -L "
              "https://raw.githubusercontent.com/tarbrow/liar-dataset/"
              "main/dataset/test.tsv -o Data/liar/test.tsv")
        return None

    cols = ["id", "label_raw", "statement", "subject", "speaker",
            "job_title", "state", "party", "barely_true", "false_cnt",
            "half_true", "mostly_true", "pants_fire", "context"]
    df = pd.read_csv(LIAR_PATH, sep="\t", header=None, names=cols)

    # Keep only rows with mappable labels
    mappable = df["label_raw"].isin(LIAR_RELIABLE | LIAR_FAKE)
    df = df[mappable].copy()
    df["label"] = df["label_raw"].apply(
        lambda x: 0 if x in LIAR_RELIABLE else 1
    )
    df = df.rename(columns={"statement": "content"})
    # Apply same preprocessing as Task_1: SnowballStemmer + stopword removal
    df["tokens_stemmed"] = df["content"].apply(_stem_text)
    print(f"  LIAR test: {len(df):,} rows  "
          f"reliable={( df['label']==0).sum():,}  "
          f"fake={(df['label']==1).sum():,}")
    return df.reset_index(drop=True)


def _plot_confusion(cm: np.ndarray, title: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    classes = ["Reliable (0)", "Fake (1)"]
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=classes, yticklabels=classes,
           xlabel="Predicted", ylabel="True", title=title)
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
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


def _metrics_row(name: str, y_true, y_pred, y_score=None) -> dict:
    """Compute and return a metrics dict for one model/dataset combo."""
    acc  = accuracy_score(y_true, y_pred)
    f1_f = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_r = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    mac  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec  = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    auc  = (roc_auc_score(y_true, y_score)
            if y_score is not None else float("nan"))
    return dict(name=name, acc=acc, f1_fake=f1_f, f1_rel=f1_r,
                macro_f1=mac, precision=prec, recall=rec, auc=auc)


def _print_row(r: dict) -> None:
    auc_str = f"{r['auc']:.4f}" if not np.isnan(r['auc']) else "  n/a  "
    print(f"  {r['name']:<32} acc={r['acc']:.4f}  "
          f"F1-fake={r['f1_fake']:.4f}  F1-rel={r['f1_rel']:.4f}  "
          f"macro={r['macro_f1']:.4f}  AUC={auc_str}")


def _results_table_png(rows: list[dict], path: str) -> None:
    """Save a formatted results summary table as PNG."""
    fig, ax = plt.subplots(figsize=(13, len(rows) * 0.65 + 1.4))
    ax.axis("off")
    headers = ["Model", "Dataset", "Accuracy", "F1-fake",
               "F1-reliable", "Macro F1", "AUC"]
    cell_data = []
    for r in rows:
        auc = f"{r['auc']:.4f}" if not np.isnan(r["auc"]) else "—"
        cell_data.append([
            r["name"], r.get("dataset", "FNC test"),
            f"{r['acc']:.4f}", f"{r['f1_fake']:.4f}",
            f"{r['f1_rel']:.4f}", f"{r['macro_f1']:.4f}", auc,
        ])
    tbl = ax.table(cellText=cell_data, colLabels=headers,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)
    # Header row styling
    for j in range(len(headers)):
        tbl[0, j].set_facecolor("#1e3a5f")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    # Highlight majority-class row
    for i, r in enumerate(rows, start=1):
        if "Majority" in r["name"]:
            for j in range(len(headers)):
                tbl[i, j].set_facecolor("#3b1f1f")
                tbl[i, j].set_text_props(color="#fca5a5")
    ax.set_title("Evaluation Results — All Models × All Datasets",
                 fontsize=12, fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# ── MAJORITY CLASS BENCHMARK ──────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def run_majority_benchmark(y_train, y_test, dataset_name: str) -> dict:
    """
    Fit a DummyClassifier(most_frequent) on training labels and evaluate on
    y_test. This is the performance FLOOR — always predicts the most common
    class seen during training regardless of input content.

    On FakeNewsCorpus the majority class is fake (1), which makes up ~94% of
    training rows after binarisation. A majority classifier therefore achieves
    ~94% accuracy while completely ignoring reliable articles — F1-reliable=0.
    Any real model must substantially outperform this floor to justify its
    computational cost.
    """
    print(f"\n  ── Majority-class benchmark ({dataset_name}) ──")
    dummy = DummyClassifier(strategy="most_frequent", random_state=42)
    dummy.fit(y_train.reshape(-1, 1), y_train)   # content ignored, labels only
    y_pred = dummy.predict(np.zeros((len(y_test), 1)))

    majority_class = int(np.bincount(y_train).argmax())
    print(f"  Always predicts class {majority_class} "
          f"({'fake' if majority_class == 1 else 'reliable'})")
    print(classification_report(
        y_test, y_pred, target_names=["Reliable (0)", "Fake (1)"],
        zero_division=0))

    row = _metrics_row(f"Majority ({dataset_name})", y_test, y_pred)
    row["dataset"] = dataset_name
    _print_row(row)
    return row


# ══════════════════════════════════════════════════════════════════════════════
# ── MODEL EVALUATION ──────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _evaluate_model(name: str, vec, clf, cal,
                    X_text, y_true,
                    conf_path: str, dataset_name: str) -> dict:
    """
    Vectorise X_text, predict, compute metrics, save confusion matrix.
    cal = calibrated classifier for probability scores (may be None).
    """
    print(f"\n  ── {name} on {dataset_name} ──")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = vec.transform(X_text.fillna("").astype(str))
        y_pred = clf.predict(X)
        y_score = (cal.predict_proba(X)[:, 1]
                   if cal is not None else None)

    print(classification_report(
        y_true, y_pred, target_names=["Reliable (0)", "Fake (1)"],
        zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    _plot_confusion(cm, f"{name}\n({dataset_name})", conf_path)

    row = _metrics_row(name, y_true, y_pred, y_score)
    row["dataset"] = dataset_name
    _print_row(row)
    return row


# ══════════════════════════════════════════════════════════════════════════════
# ── MAIN ──────────────────────────════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:

    os.makedirs("Data", exist_ok=True)

    print("═" * 70)
    print("  Task 4 — Evaluation: Test Set + LIAR + Majority Benchmark")
    print("═" * 70)

    # ── Step 1: Load train labels (majority benchmark needs class distribution)
    _progress("Loading train labels for majority benchmark ...")
    train_raw = pd.read_parquet(TRAIN_PATH)
    train     = _binarise_fnc(train_raw)
    y_train   = train["label"].values
    print(f"  Train labels — fake: {(y_train==1).sum():,}  "
          f"reliable: {(y_train==0).sum():,}  "
          f"majority={'fake' if y_train.mean()>0.5 else 'reliable'}")

    # ── Step 2: Load LOCKED test set (first and only use) ─────────────────────
    _progress("Loading LOCKED test set ...")
    print("  !! FIRST USE OF TEST DATA — no model decisions after this point !!")
    test_raw = pd.read_parquet(TEST_PATH)
    test     = _binarise_fnc(test_raw)
    y_test   = test["label"].values
    X_test   = test[TEXT_COL]
    print(f"  Test  — fake: {(y_test==1).sum():,}  "
          f"reliable: {(y_test==0).sum():,}  "
          f"({(y_test==0).mean()*100:.1f}% reliable)")

    # ── Step 3: Load models ───────────────────────────────────────────────────
    _progress("Loading saved models ...")

    def _load(path):
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found — skipping.")
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                with open(path, "rb") as f:
                    return _compat_load(f)
            except Exception as exc:
                print(f"  WARNING: could not load {path}: {exc}")
                return None

    bow_vec_raw  = _load(BOW_VEC_PATH)
    lr           = _load(LR_PATH)
    tfidf_raw    = _load(TFIDF_PATH)
    svm          = _load(SVM_PATH)
    svm_cal      = _load(CAL_PATH)
    nb_vec_raw   = _load(NB_VEC_PATH)
    nb           = _load(NB_PATH)
    mlp_vec_raw  = _load(MLP_VEC_PATH)
    mlp          = _load(MLP_PATH)

    # ── Freeze vectorizers immediately after loading ───────────────────────────
    bow_vec  = FrozenVectorizer(bow_vec_raw)  if bow_vec_raw  is not None else None
    tfidf    = FrozenVectorizer(tfidf_raw)    if tfidf_raw    is not None else None
    nb_vec   = FrozenVectorizer(nb_vec_raw)   if nb_vec_raw   is not None else None
    mlp_vec  = FrozenVectorizer(mlp_vec_raw)  if mlp_vec_raw  is not None else None
    print("  Vectorizers frozen — .fit() and .fit_transform() disabled.")
    if nb  is not None: print("  ComplementNB loaded (nb_model.pkl).")
    if mlp is not None: print("  MLP loaded (mlp_model.pkl).")

    # ── Step 4: MAJORITY BENCHMARK ────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  MAJORITY-CLASS BENCHMARK")
    print("  Baseline floor: always predicts the most common training class.")
    print("  A real model must substantially outperform this to be credible.")
    print("═" * 70)

    all_rows = []
    maj_fnc = run_majority_benchmark(y_train, y_test, "FNC test")
    all_rows.append(maj_fnc)

    # ── Step 5: SIMPLE MODEL on FNC test ──────────────────────────────────────
    print("\n" + "═" * 70)
    print("  SIMPLE MODEL — BoW + Logistic Regression (Task_2)")
    print("═" * 70)

    if bow_vec is not None and lr is not None:
        row = _evaluate_model(
            name        = "Simple (BoW + LR)",
            vec         = bow_vec,
            clf         = lr,
            cal         = None,
            X_text      = X_test,
            y_true      = y_test,
            conf_path   = "Data/confusion_test_simple.png",
            dataset_name= "FNC test",
        )
        all_rows.append(row)
    else:
        print("  Skipped — models not found. Run Task_2.py first.")

    # ── Step 6: ADVANCED MODEL on FNC test ────────────────────────────────────
    print("\n" + "═" * 70)
    print("  ADVANCED MODEL — TF-IDF + LinearSVC (Task_3)")
    print("═" * 70)

    if tfidf is not None and svm is not None:
        row = _evaluate_model(
            name        = "Advanced (TF-IDF + SVM)",
            vec         = tfidf,
            clf         = svm,
            cal         = svm_cal,
            X_text      = X_test,
            y_true      = y_test,
            conf_path   = "Data/confusion_test_advanced.png",
            dataset_name= "FNC test",
        )
        all_rows.append(row)
    else:
        print("  Skipped — models not found. Run Task_3.py first.")

    # ── Step 6c: COMPLEMENTNB on FNC test ─────────────────────────────────────
    print("\n" + "═" * 70)
    print("  COMPLEMENTNB — TF-IDF + ComplementNB (Task_2b)")
    print("═" * 70)

    if nb_vec is not None and nb is not None:
        row = _evaluate_model(
            name        = "ComplementNB (TF-IDF)",
            vec         = nb_vec,
            clf         = nb,
            cal         = nb,          # NB has native predict_proba
            X_text      = X_test,
            y_true      = y_test,
            conf_path   = "Data/confusion_test_nb.png",
            dataset_name= "FNC test",
        )
        all_rows.append(row)
    else:
        print("  Skipped — models not found. Run Task_2b.py first.")

    # ── Step 6d: MLP on FNC test ───────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  MLP NEURAL NET — TF-IDF + MLPClassifier (Task_3b)")
    print("═" * 70)

    if mlp_vec is not None and mlp is not None:
        row = _evaluate_model(
            name        = "MLP Neural Net (TF-IDF)",
            vec         = mlp_vec,
            clf         = mlp,
            cal         = mlp,         # MLPClassifier has native predict_proba
            X_text      = X_test,
            y_true      = y_test,
            conf_path   = "Data/confusion_test_mlp.png",
            dataset_name= "FNC test",
        )
        all_rows.append(row)
    else:
        print("  Skipped — models not found. Run Task_3b.py first.")

    # ── Step 7: LOCK CHECKPOINT ───────────────────────────────────────────────
    # Models are fully evaluated on FNC test. No further model decisions.
    # LIAR data is loaded NOW — after all FNC evaluation is complete.
    # Vectorizers are already frozen above. Any .fit() call will hard-crash.
    print("\n" + "█" * 70)
    print("  MODELS LOCKED — no parameters, thresholds, or vocabulary")
    print("  may change after this point. LIAR data entering memory now.")
    print("█" * 70)

    # ── Step 8: LIAR EVALUATION ───────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  LIAR DATASET — cross-domain evaluation (no retraining)")
    print("═" * 70)

    liar = _load_liar()
    if liar is not None:
        y_liar   = liar["label"].values
        X_liar   = liar[TEXT_COL]

        maj_liar = run_majority_benchmark(y_train, y_liar, "LIAR")
        all_rows.append(maj_liar)

        if bow_vec is not None and lr is not None:
            row = _evaluate_model(
                name        = "Simple (BoW + LR)",
                vec         = bow_vec,
                clf         = lr,
                cal         = None,
                X_text      = X_liar,
                y_true      = y_liar,
                conf_path   = "Data/confusion_liar_simple.png",
                dataset_name= "LIAR",
            )
            all_rows.append(row)

        if tfidf is not None and svm is not None:
            row = _evaluate_model(
                name        = "Advanced (TF-IDF + SVM)",
                vec         = tfidf,
                clf         = svm,
                cal         = svm_cal,
                X_text      = X_liar,
                y_true      = y_liar,
                conf_path   = "Data/confusion_liar_advanced.png",
                dataset_name= "LIAR",
            )
            all_rows.append(row)

        if nb_vec is not None and nb is not None:
            row = _evaluate_model(
                name        = "ComplementNB (TF-IDF)",
                vec         = nb_vec,
                clf         = nb,
                cal         = nb,
                X_text      = X_liar,
                y_true      = y_liar,
                conf_path   = "Data/confusion_liar_nb.png",
                dataset_name= "LIAR",
            )
            all_rows.append(row)

        if mlp_vec is not None and mlp is not None:
            row = _evaluate_model(
                name        = "MLP Neural Net (TF-IDF)",
                vec         = mlp_vec,
                clf         = mlp,
                cal         = mlp,
                X_text      = X_liar,
                y_true      = y_liar,
                conf_path   = "Data/confusion_liar_mlp.png",
                dataset_name= "LIAR",
            )
            all_rows.append(row)
    else:
        print("  LIAR skipped — download the file first (see module docstring).")

    # ── Step 8: Summary table ─────────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  SUMMARY — ALL MODELS × ALL DATASETS")
    print("═" * 70)
    print(f"  {'Model':<32} {'Dataset':<12} {'Acc':>7} {'F1-fake':>8} "
          f"{'F1-rel':>8} {'MacroF1':>9} {'AUC':>8}")
    print("  " + "─" * 88)
    for r in all_rows:
        auc = f"{r['auc']:.4f}" if not np.isnan(r["auc"]) else "    n/a"
        flag = " ← FLOOR" if "Majority" in r["name"] else ""
        print(f"  {r['name']:<32} {r.get('dataset','?'):<12} "
              f"{r['acc']:>7.4f} {r['f1_fake']:>8.4f} {r['f1_rel']:>8.4f} "
              f"{r['macro_f1']:>9.4f} {auc:>8}{flag}")

    # ── Step 9: Domain gap ────────────────────────────────────────────────────
    gap = {}
    fnc_rows  = {r["name"]: r for r in all_rows if r.get("dataset") == "FNC test"}
    liar_rows = {r["name"]: r for r in all_rows if r.get("dataset") == "LIAR"}
    for name in fnc_rows:
        if name in liar_rows:
            delta = liar_rows[name]["macro_f1"] - fnc_rows[name]["macro_f1"]
            gap[name] = {
                "fnc_macro_f1":  round(fnc_rows[name]["macro_f1"],  4),
                "liar_macro_f1": round(liar_rows[name]["macro_f1"], 4),
                "delta":         round(delta, 4),
            }
            print(f"\n  Domain gap [{name}]: "
                  f"FNC={gap[name]['fnc_macro_f1']:.4f}  "
                  f"LIAR={gap[name]['liar_macro_f1']:.4f}  "
                  f"Δ={delta:+.4f}")

    gap_path = "Data/domain_gap_delta.json"
    with open(gap_path, "w") as f:
        json.dump(gap, f, indent=2)
    print(f"\n  Saved → {gap_path}")

    # ── Step 10: Results table PNG ────────────────────────────────────────────
    _results_table_png(all_rows, "Data/results_table.png")

    # ── Step 11: Log experiment ───────────────────────────────────────────────
    log_experiment(
        tag     = "task4_evaluation",
        params  = {"test_set": "FNC", "cross_domain": "LIAR"},
        metrics = {r["name"] + "_" + r.get("dataset", "?"): r["macro_f1"]
                   for r in all_rows},
        files   = ["Data/results_table.png", gap_path],
    )

    print("\n[Task 4] Done.")


if __name__ == "__main__":
    main()
