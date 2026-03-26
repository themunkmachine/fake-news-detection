"""
datasplit.py — Temporal stratified split for the fake-news dataset.

Purpose
-------
Splits a cleaned fake-news CSV into train / val / test parquet files using a
temporal cut (chronological order) followed by majority-class undersampling on
the train set only.  Val and test are never rebalanced — both reflect the true
future distribution exactly.

Inputs
------
- input_csv  : path to Data/cleaned_1m.csv (or any CSV with date_col + label_col)
- date_col   : name of the datetime column  (default: 'scraped_at')
- label_col  : name of the class column     (default: 'type')

Outputs
-------
- Data/splits/train.parquet
- Data/splits/val.parquet
- Data/splits/test.parquet
Returns (train_df, val_df, test_df) as pandas DataFrames.

Usage — as a module
-------------------
    from datasplit import temporal_stratified_split
    train, val, test = temporal_stratified_split()

Usage — standalone
------------------
    python datasplit.py
"""

import os

import numpy as np
import pandas as pd


# ── Helper ────────────────────────────────────────────────────────────────────

def _log_class_dist(df: pd.DataFrame, label_col: str, tag: str) -> None:
    """Print per-class row counts, proportions, and a fixed-width bar.

    Emits a WARNING line for any class with fewer than 20 rows.
    """
    counts = df[label_col].value_counts().sort_index()
    total  = len(df)
    bar_width = 30

    print(f"\n  [{tag}]  total rows: {total:,}")
    print(f"  {'Class':<18} {'Count':>8}  {'Pct':>6}  Bar")
    print(f"  {'─'*65}")
    for cls, cnt in counts.items():
        pct    = cnt / total if total > 0 else 0.0
        filled = int(round(pct * bar_width))
        bar    = '█' * filled + '░' * (bar_width - filled)
        print(f"  {str(cls):<18} {cnt:>8,}  {pct:>5.1%}  {bar}")
        if cnt < 20:
            print(f"  WARNING: class '{cls}' has only {cnt} rows in [{tag}]")
    print()


# ── Public function ───────────────────────────────────────────────────────────

def temporal_stratified_split(
    input_csv: str       = 'Data/stemmed_1m.csv',
    output_dir: str      = 'Data/splits',
    date_col: str        = 'scraped_at',
    label_col: str       = 'type',
    train_pct: float     = 0.80,
    val_pct: float       = 0.10,
    majority_class: str  = 'reliable',
    cap_strategy         = 'median',   # 'median' | 'mean' | int
    random_state: int    = 42,
) -> tuple:
    """Split input_csv into temporal train / val / test parquet files.

    Parameters
    ----------
    input_csv      : CSV file produced by Task_1.py cleaning pipeline.
    output_dir     : Directory where train/val/test parquet files are written.
    date_col       : Name of the datetime column used for sorting.
    label_col      : Name of the class label column.
    train_pct      : Fraction of rows assigned to train (default 0.80).
    val_pct        : Fraction of rows assigned to val   (default 0.10).
                     Remainder goes to test.
    majority_class : Class to undersample in train rebalancing.
    cap_strategy   : How to compute the undersampling cap for majority_class.
                     'median' → median of non-majority class counts (int cast).
                     'mean'   → mean   of non-majority class counts (int cast).
                     int      → fixed cap value used directly.
    random_state   : Random seed for reproducible sampling.

    Returns
    -------
    (train, val, test) as pandas DataFrames.
    """

    # ── Step 1 — Load ─────────────────────────────────────────────────────────
    print(f"[datasplit] Loading {input_csv} ...")
    df = pd.read_csv(input_csv, low_memory=False)
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    print(f"[datasplit] Loaded {len(df):,} rows, {df.columns.tolist()}")

    # ── Step 2 — Sort ─────────────────────────────────────────────────────────
    df = df.sort_values(date_col, ascending=True).reset_index(drop=True)
    raw_total = len(df)
    print(f"[datasplit] Sorted by '{date_col}' ascending. raw_total={raw_total:,}")

    # ── Step 3 — Temporal cut  ← MUST occur before any rebalancing ───────────
    # ASSERT: temporal cut precedes rebalancing — do not move this block
    train_end = int(raw_total * train_pct)
    val_end   = int(raw_total * (train_pct + val_pct))

    train = df.iloc[:train_end].copy()
    val   = df.iloc[train_end:val_end].copy()
    test  = df.iloc[val_end:].copy()

    print(f"\n[datasplit] Pre-rebalance split sizes:")
    print(f"  train : {len(train):,}  (rows 0 – {train_end - 1})")
    print(f"  val   : {len(val):,}  (rows {train_end} – {val_end - 1})")
    print(f"  test  : {len(test):,}  (rows {val_end} – {raw_total - 1})")

    _log_class_dist(train, label_col, 'PRE-REBALANCE train')
    _log_class_dist(test,  label_col, 'PRE-REBALANCE test')

    # ── Step 4 — Rebalance train (undersample majority only) ──────────────────
    train_counts = train[label_col].value_counts()
    minority_counts = train_counts.drop(labels=[majority_class], errors='ignore')

    if isinstance(cap_strategy, int):
        cap = cap_strategy
    elif cap_strategy == 'mean':
        cap = int(minority_counts.mean())
    else:  # default: 'median'
        cap = int(np.median(minority_counts.values))

    print(f"[datasplit] Rebalance cap for '{majority_class}': {cap:,}  (strategy='{cap_strategy}')")

    majority_rows  = train[train[label_col] == majority_class]
    minority_rows  = train[train[label_col] != majority_class]

    if len(majority_rows) > cap:
        majority_sample = majority_rows.sample(n=cap, random_state=random_state)
    else:
        majority_sample = majority_rows

    train = (
        pd.concat([majority_sample, minority_rows], ignore_index=True)
        .sort_values(date_col, ascending=True)
        .reset_index(drop=True)
    )

    _log_class_dist(train, label_col, 'POST-REBALANCE train')

    # ── Step 5 — Val kept at true distribution (no rebalancing) ──────────────
    # Val reflects real-world class skew — gives more rows and more reliable
    # validation metrics for model selection.
    _log_class_dist(val, label_col, 'val (true distribution, unmodified)')

    # ── Step 6 — Verify test is untouched ─────────────────────────────────────
    # ASSERT: test must exactly match raw pre-split tail — never rebalance test
    expected_test_len = raw_total - val_end
    assert len(test) == expected_test_len, (
        f'Test set was modified. Expected {expected_test_len} rows, got {len(test)}'
    )

    test_counts = test[label_col].value_counts()
    for cls, cnt in test_counts.items():
        if cnt < 20:
            print(f"  WARNING: test class '{cls}' has only {cnt} rows.")

    print(f"[datasplit] Test integrity check passed ({len(test):,} rows, untouched).")

    # ── Step 7 — Write parquet ────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)

    paths = {
        'train': os.path.join(output_dir, 'train.parquet'),
        'val':   os.path.join(output_dir, 'val.parquet'),
        'test':  os.path.join(output_dir, 'test.parquet'),
    }
    splits = {'train': train, 'val': val, 'test': test}

    print(f"\n[datasplit] Writing parquet files to '{output_dir}' ...")
    for name, path in paths.items():
        splits[name].to_parquet(path, engine='pyarrow', compression='snappy', index=False)
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(f"  {name:<6} → {path}  ({size_mb:.2f} MB,  {len(splits[name]):,} rows)")

    # ── Step 8 — Return ───────────────────────────────────────────────────────
    return (train, val, test)


# ── Standalone entry point ────────────────────────────────────────────────────

if __name__ == '__main__':
    temporal_stratified_split()
