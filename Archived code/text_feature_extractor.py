"""
text_feature_extractor.py
─────────────────────────
Feature extraction pipeline for news classification.
Extracts structural, stylometric, and metadata features using
parallel processing with Dask + Parquet output.

Dependencies
------------
    pip install textstat vaderSentiment

Usage
-----
    from text_feature_extractor import process_to_parquet, csv_to_parquet

    train = dd.read_parquet("Data/data.parquet/train/")
    process_to_parquet(train, name="X_train")

    process_to_parquet("Data/train/")

    features = dd.read_parquet("Data/X_train/", engine="pyarrow")

Note
----
Always call process_to_parquet() inside an `if __name__ == "__main__":` guard
when using it in a script -- required for multiprocessing on Windows/macOS.
"""

from __future__ import annotations

import gc
import glob
import inspect
import os
import re
import time
from multiprocessing import Pool, cpu_count
from typing import Iterator, Union

import dask.dataframe as dd
import numpy as np
import pandas as pd
import textstat
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# ── Constants ─────────────────────────────────────────────────────────────────

CHUNK_SIZE  = 10_000
BATCH_SIZE  = 500
NUM_WORKERS = min(cpu_count() - 1, 14)

# All columns consumed from the source data
CONSUMED_COLS = ["content", "title", "domain", "authors", "url",
                 "meta_keywords", "meta_description"]

# Stylometric feature names — order must match _process_text_row output
STYLE_FEATURE_NAMES = [
    "content_len",
    "title_len",
    "caps_ratio",
    "exclaim_count",
    "question_count",
    "ellipsis_count",
    "type_token_ratio",
    "flesch_reading_ease",
    "gunning_fog",
    "avg_sent_len",
    "vader_compound",
    "vader_neg",
    "vader_pos",
    "url_count_in_text",
    "has_disclaimer",
]


# ── Worker (top-level — required for multiprocessing pickling) ────────────────

def _process_text_row(args: tuple[str, str]) -> np.ndarray:
    """
    Compute stylometric features for a single (content, title) pair.
    Runs inside a worker process — imports are inherited via fork on Linux.
    """
    content, title = args
    result = np.zeros(len(STYLE_FEATURE_NAMES), dtype=np.float32)

    c = content if isinstance(content, str) else ""
    t = title   if isinstance(title,   str) else ""

    # Basic lengths
    c_words = c.split()
    result[0] = len(c)                                    # content_len
    result[1] = len(t)                                    # title_len

    if not c_words:
        return result

    # Capitalisation — conspiracy/clickbait abuse ALL CAPS
    caps        = sum(1 for w in c_words if w.isupper() and len(w) > 2)
    result[2]   = caps / len(c_words)                     # caps_ratio

    # Punctuation intensity
    result[3]   = float(c.count("!"))                     # exclaim_count
    result[4]   = float(c.count("?"))                     # question_count
    result[5]   = float(c.count("..."))                   # ellipsis_count

    # Lexical diversity
    unique      = len(set(w.lower() for w in c_words))
    result[6]   = unique / len(c_words)                   # type_token_ratio

    # Readability (textstat)
    try:
        result[7] = textstat.flesch_reading_ease(c)       # flesch_reading_ease
        result[8] = textstat.gunning_fog(c)               # gunning_fog
    except Exception:
        pass

    # Average sentence length
    sents       = [s.strip() for s in re.split(r"[.!?]", c) if s.strip()]
    result[9]   = len(c_words) / max(len(sents), 1)       # avg_sent_len

    # Sentiment (VADER handles informal/noisy text well)
    try:
        vader  = SentimentIntensityAnalyzer()
        vs     = vader.polarity_scores(c[:3000])          # cap for speed
        result[10] = vs["compound"]                       # vader_compound
        result[11] = vs["neg"]                            # vader_neg
        result[12] = vs["pos"]                            # vader_pos
    except Exception:
        pass

    # Embedded URLs (boilerplate/spam signal)
    result[13]  = float(len(re.findall(r"https?://", c))) # url_count_in_text

    # Disclaimer/boilerplate footer (common in scrape artifacts)
    result[14]  = float(bool(re.search(
        r"(subscribe|copyright|all rights reserved|disclaimer|privacy policy)",
        c[-500:], re.I
    )))                                                    # has_disclaimer

    return result


# ── Structural features (vectorized — no pool needed) ────────────────────────

def _build_structural_features(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    Fast vectorized structural/metadata features.
    All signals derived without per-row Python loops.
    """
    df = pd.DataFrame(index=chunk.index)

    # Domain — kept as string; LightGBM handles categorical natively
    df["domain"] = chunk["domain"].fillna("unknown").astype(str)

    # Author signals — reliable sources almost always have named authors
    auth = chunk["authors"].fillna("")
    df["has_author"]   = (auth.str.strip() != "").astype(np.int8)
    df["author_count"] = auth.apply(
        lambda x: len([a for a in str(x).split(",") if a.strip()]) if x else 0
    ).astype(np.int16)

    # Metadata completeness — fake/junk sources skip SEO fields
    df["has_meta_desc"] = (
        chunk["meta_description"].fillna("").str.strip() != ""
    ).astype(np.int8)

    df["has_keywords"]  = chunk["meta_keywords"].fillna("['']").apply(
        lambda x: int(str(x).strip() not in ("['']", "[]", "", "None"))
    ).astype(np.int8)

    # URL depth — fake sites often use deep/keyword-stuffed paths
    urls = chunk["url"].fillna("")
    df["url_path_depth"] = urls.apply(
        lambda u: len([p for p in str(u).split("/")[3:] if p]) if u else 0
    ).astype(np.int8)

    df["url_has_numbers"] = urls.str.contains(
        r"/\d{4,}/", regex=True, na=False
    ).astype(np.int8)

    return df


# ── Stylometric feature assembly ──────────────────────────────────────────────

def _parallel_style(rows: list[tuple[str, str]], pool: Pool) -> np.ndarray:
    results: list[np.ndarray] = []
    for i in range(0, len(rows), BATCH_SIZE):
        results.extend(pool.map(_process_text_row, rows[i : i + BATCH_SIZE]))
    return np.array(results, dtype=np.float32)


def _build_style_df(chunk: pd.DataFrame, style_arr: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        style_arr,
        columns=STYLE_FEATURE_NAMES,
        index=chunk.index,
    )


# ── Private helpers ───────────────────────────────────────────────────────────

def _infer_name(var: object, caller_locals: dict) -> str | None:
    return next(
        (k for k, v in caller_locals.items() if v is var and not k.startswith("_")),
        None,
    )


def _count_done_partitions(output_dir: str) -> int:
    return len(glob.glob(os.path.join(output_dir, "part.*.parquet")))


def _select_cols(df_cols: list[str], content_col: str, label_col: str) -> list[str]:
    """Select all available feature columns plus label if present."""
    wanted = [content_col] + [c for c in CONSUMED_COLS if c != content_col]
    cols   = [c for c in wanted if c in df_cols]
    if label_col in df_cols:
        cols.append(label_col)
    return list(dict.fromkeys(cols))  # deduplicate, preserve order


def _partition_iter(
    data:            Union[str, "dd.DataFrame", pd.DataFrame],
    partitions_done: int,
    content_col:     str,
    label_col:       str,
    chunk_size:      int,
) -> Iterator[tuple[int, pd.DataFrame]]:
    if isinstance(data, str):
        ddf  = dd.read_parquet(data, engine="pyarrow")
        cols = _select_cols(list(ddf.columns), content_col, label_col)
        ddf  = ddf[cols]
        for i in range(partitions_done, ddf.npartitions):
            yield i, ddf.get_partition(i).compute().reset_index(drop=True)

    elif isinstance(data, dd.DataFrame):
        cols = _select_cols(list(data.columns), content_col, label_col)
        ddf  = data[cols]
        for i in range(partitions_done, ddf.npartitions):
            yield i, ddf.get_partition(i).compute().reset_index(drop=True)

    elif isinstance(data, pd.DataFrame):
        cols      = _select_cols(list(data.columns), content_col, label_col)
        rows_done = partitions_done * chunk_size
        df        = data[cols].iloc[rows_done:].reset_index(drop=True)
        for i, start in enumerate(range(0, len(df), chunk_size)):
            yield partitions_done + i, df.iloc[start : start + chunk_size]

    else:
        raise TypeError(
            f"'data' must be a Parquet path, dask.DataFrame, or pd.DataFrame, "
            f"got {type(data).__name__!r}"
        )


# ── Public API ────────────────────────────────────────────────────────────────

def process_to_parquet(
    data:        Union[str, "dd.DataFrame", pd.DataFrame],
    name:        str | None = None,
    output_dir:  str        = "Data",
    content_col: str        = "content",
    label_col:   str        = "type",
    resume:      bool       = True,
    verbose:     bool       = True,
    total_rows:  int | None = None,
    chunk_size:  int        = CHUNK_SIZE,
) -> str:
    """
    Extract structural + stylometric features and write results to Parquet.
    Returns: absolute path of the output Parquet directory.
    """
    if name is None:
        if isinstance(data, str):
            stem = os.path.splitext(os.path.basename(data.rstrip("/\\")))[0]
            name = stem.replace("*", "all") or "processed_output"
        else:
            name = (
                _infer_name(data, inspect.currentframe().f_back.f_locals)
                or "processed_output"
            )

    out_path = os.path.join(output_dir, name)
    os.makedirs(out_path, exist_ok=True)

    partitions_done = _count_done_partitions(out_path) if resume else 0
    if verbose:
        if partitions_done:
            print(f"Resuming -- {partitions_done} partition(s) already in {out_path!r}\n")
        else:
            print("Starting fresh\n")

    rows_written = partitions_done * chunk_size
    part_num     = 0
    start_time   = time.time()

    if verbose:
        print(f"Processing with {NUM_WORKERS} parallel workers...\n")

    pool = Pool(processes=NUM_WORKERS)

    try:
        for part_idx, chunk in _partition_iter(
            data, partitions_done, content_col, label_col, chunk_size
        ):
            t0 = time.time()
            if verbose:
                print(f"Partition {part_idx + 1}: ", end="", flush=True)

            # Structural features — vectorized, no pool
            struct = _build_structural_features(chunk)

            # Stylometric features — parallel per-row
            rows      = list(zip(
                chunk[content_col].fillna("").tolist(),
                chunk["title"].fillna("").tolist() if "title" in chunk.columns
                    else [""] * len(chunk),
            ))
            style_arr = _parallel_style(rows, pool)
            style     = _build_style_df(chunk, style_arr)

            # Combine
            features = pd.concat([struct, style], axis=1)

            if label_col in chunk.columns:
                features["target"] = chunk[label_col].values

            part_file = os.path.join(out_path, f"part.{part_idx:04d}.parquet")
            features.to_parquet(part_file, index=False, engine="pyarrow")

            part_num     += 1
            rows_written += len(chunk)
            del features, struct, style, style_arr, rows
            gc.collect()

            if verbose:
                elapsed = time.time() - start_time
                rate    = rows_written / max(elapsed, 1e-9)
                chunk_t = time.time() - t0
                if total_rows and rate > 0:
                    eta = (total_rows - rows_written) / rate / 60
                    print(
                        f"v {rows_written:,}/{total_rows / 1e6:.1f}M "
                        f"| {rate:.0f} r/s | {chunk_t:.1f}s | ETA {eta:.0f}m"
                    )
                else:
                    print(f"v {rows_written:,} rows | {rate:.0f} r/s | {chunk_t:.1f}s")

    except KeyboardInterrupt:
        if verbose:
            print("\n\nInterrupted -- partial results saved.")
        pool.terminate()
        pool.join()
        return os.path.abspath(out_path)

    except Exception as exc:
        if verbose:
            print(f"\n\nError at partition {part_num}: {exc}")
            print(f"Progress saved: ~{rows_written:,} rows")
        pool.terminate()
        pool.join()
        raise

    pool.close()
    pool.join()

    if verbose:
        elapsed = time.time() - start_time
        print(f"\nDone! {elapsed / 60:.1f} min total")
        if total_rows:
            print(f"Average speed: {total_rows / elapsed:.0f} rows/second")
        print(f"Output -> {os.path.abspath(out_path)}")

    return os.path.abspath(out_path)


def csv_to_parquet(
    csv_path:    str,
    output_dir:  str  = "Data",
    content_col: str  = "content",
    label_col:   str  = "type",
    blocksize:   str  = "128MB",
    verbose:     bool = True,
) -> str:
    """
    One-time migration: convert a CSV file to partitioned Parquet using Dask.
    Preserves all feature-relevant columns. Returns absolute path of output dir.
    """
    stem     = os.path.splitext(os.path.basename(csv_path))[0]
    out_path = os.path.join(output_dir, stem)

    if verbose:
        print(f"Converting {csv_path!r} -> {out_path!r} ...")

    # Read all columns — we need domain, title, authors, etc. downstream
    ddf = dd.read_csv(
        csv_path,
        dtype={label_col: "str"},
        on_bad_lines="skip",
        blocksize=blocksize,
        encoding="utf-8",
        encoding_errors="ignore",
    )

    # Keep only the columns we actually use
    keep = [c for c in CONSUMED_COLS + [label_col] if c in ddf.columns]
    ddf  = ddf[keep]

    ddf.to_parquet(
        out_path,
        engine="pyarrow",
        write_index=False,
        overwrite=True,
        compression="snappy",
    )

    if verbose:
        print(f"Parquet written -> {os.path.abspath(out_path)}")

    return os.path.abspath(out_path)
