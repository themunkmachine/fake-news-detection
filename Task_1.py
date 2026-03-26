import pandas as pd
import gc
import os
import re
import time
import pickle
import collections
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import psutil
from multiprocessing import Pool, cpu_count
from itertools import islice

# ── Optional fast libs ────────────────────────────────────────────────────────
try:
    import ftfy
    HAS_FTFY = True
except ImportError:
    HAS_FTFY = False

try:
    from unidecode import unidecode
    HAS_UNIDECODE = True
except ImportError:
    HAS_UNIDECODE = False

# ── NLTK setup ────────────────────────────────────────────────────────────────
import nltk
for resource in ["stopwords", "punkt"]:
    try:
        nltk.data.find(f"corpora/{resource}" if resource == "stopwords" else f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

from datasplit import temporal_stratified_split
from preprocessing import STOPWORDS, stem_text as _stem_prune  # single source of truth

# ── Pre-compiled regexes ──────────────────────────────────────────────────────
_RE_URL   = re.compile(r'(?:https?://|www\.)\S+', re.IGNORECASE)
_RE_EMAIL = re.compile(r'[\w.+\-]+@[\w\-]+\.[\w.]+')
_RE_PHONE = re.compile(r'(?<!\w)(?:\+?\d[\d\s\-().]{6,}\d)(?!\w)')
_RE_PUNCT = re.compile(r'[^\w\s]')
_RE_NL    = re.compile(r'[\r\n\t]+')
_RE_WS    = re.compile(r' {2,}')


# ── Worker functions (must be top-level for pickling) ─────────────────────────
def _fast_clean(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    if HAS_FTFY:
        text = ftfy.fix_text(text)
    if HAS_UNIDECODE:
        text = unidecode(text, errors="replace")
    text = text.lower()
    text = _RE_NL.sub(" ", text)
    text = _RE_URL.sub("<URL>", text)
    text = _RE_EMAIL.sub("<EMAIL>", text)
    text = _RE_PHONE.sub("<PHONE>", text)
    text = _RE_PUNCT.sub("", text)
    text = _RE_WS.sub(" ", text).strip()
    return text



def _clean_batch(texts: list) -> list:
    return [_fast_clean(t) for t in texts]


def _stem_prune_batch(texts: list) -> list:
    return [_stem_prune(t) for t in texts]


def _clean_and_stem_batch(texts: list) -> tuple:
    """Returns (cleaned_texts, stemmed_texts) in one worker round-trip."""
    cleaned = [_fast_clean(t) for t in texts]
    stemmed = [_stem_prune(c) for c in cleaned]
    return cleaned, stemmed


# ── Utilities ─────────────────────────────────────────────────────────────────
def _count_rows(filepath: str) -> int:
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        return max(sum(1 for _ in f) - 1, 0)


def _format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{int(seconds//3600)}h {int((seconds%3600)//60)}m"


def _mem_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024


def _print_progress(chunk_idx, total_chunks, elapsed, label):
    pct      = (chunk_idx / total_chunks) * 100
    avg_time = elapsed / chunk_idx
    eta      = avg_time * (total_chunks - chunk_idx)
    bar_len  = 30
    filled   = int(bar_len * chunk_idx / total_chunks)
    bar      = "█" * filled + "░" * (bar_len - filled)
    line = (
        f"[{label}] [{bar}] {chunk_idx}/{total_chunks} ({pct:.1f}%) | "
        f"Elapsed: {_format_time(elapsed)} | ETA: {_format_time(eta)} | "
        f"{avg_time:.2f}s/chunk | RAM: {_mem_mb():.0f}MB"
    )
    print(f"\033[2K\r{line}", end="", flush=True)
    if chunk_idx % 50 == 0 or chunk_idx == total_chunks:
        print()


# ── Counter flush / merge ─────────────────────────────────────────────────────
def _flush_counter(counter: collections.Counter, flush_dir: str, flush_idx: int):
    os.makedirs(flush_dir, exist_ok=True)
    path = os.path.join(flush_dir, f"counter_{flush_idx:05d}.pkl")
    with open(path, "wb") as f:
        pickle.dump(counter, f, protocol=pickle.HIGHEST_PROTOCOL)
    counter.clear()
    gc.collect()


def _merge_counter_flushes(flush_dir: str) -> collections.Counter:
    merged = collections.Counter()
    files  = sorted(f for f in os.listdir(flush_dir) if f.endswith(".pkl"))
    print(f"  Merging {len(files)} counter shards...", end="", flush=True)
    for fname in files:
        path = os.path.join(flush_dir, fname)
        with open(path, "rb") as f:
            merged.update(pickle.load(f))
        os.remove(path)
    print(" done.")
    return merged


def _write_tokens_streaming(cleaned_texts, f):
    for text in cleaned_texts:
        for tok in text.split():
            f.write(tok)
            f.write("\n")


# ── Core processing — cleans AND stems in one pass ───────────────────────────
def process_dataset_chunked(
    input_csv: str,
    out_csv: str,
    out_tokens_txt: str,
    out_stemmed_csv: str,
    out_stemmed_tokens_txt: str,
    chunksize: int = 20_000,
    flush_every: int = 10,
    max_ram_mb: int = 4_000,
    label: str = None,
) -> dict:
    """
    Single-pass processing. Returns:
      {
        "raw":     Counter of cleaned tokens (before stemming/pruning),
        "stemmed": Counter of stemmed+pruned tokens,
      }
    """
    label     = label or os.path.basename(input_csv)
    n_cores   = cpu_count()
    counter_raw     = collections.Counter()
    counter_stemmed = collections.Counter()
    flush_raw_idx = flush_stem_idx = 0
    flush_raw_dir  = f"Data/.cache_{label}_raw"
    flush_stem_dir = f"Data/.cache_{label}_stem"

    total_rows   = _count_rows(input_csv)
    total_chunks = max((total_rows + chunksize - 1) // chunksize, 1)

    # Peek at column names — carry publish_date and type through to output
    _peek     = pd.read_csv(input_csv, nrows=0, low_memory=False)
    meta_cols = [c for c in ["scraped_at", "type"] if c in _peek.columns]
    del _peek

    print(f"\n[{label}] Starting processing")
    print(f"  Rows       : {total_rows:,}")
    print(f"  Chunks     : {total_chunks} × {chunksize:,} rows")
    print(f"  CPU cores  : {n_cores}")
    print(f"  Stopwords  : {len(STOPWORDS):,} terms")
    print(f"  Stemmer    : SnowballStemmer (English)")
    print(f"  Meta cols  : {meta_cols}")
    print()

    # Init output files
    pd.DataFrame(columns=["content"] + meta_cols + ["tokens"]).to_csv(out_csv, index=False)
    pd.DataFrame(columns=["content"] + meta_cols + ["tokens_stemmed"]).to_csv(out_stemmed_csv, index=False)
    for path in [out_tokens_txt, out_stemmed_tokens_txt]:
        with open(path, "w", encoding="utf-8") as f:
            f.write("tokens\n")

    start = time.perf_counter()

    with Pool(processes=n_cores, maxtasksperchild=20) as pool:
        for chunk_idx, chunk in enumerate(
            pd.read_csv(
                input_csv,
                chunksize=chunksize,
                low_memory=False,
                dtype={"Unnamed: 0": str},
            ),
            start=1,
        ):
            texts = chunk["content"].fillna("").tolist()

            # ── Single worker round-trip returns BOTH cleaned and stemmed ──
            batches = [b.tolist() for b in np.array_split(texts, n_cores) if len(b)]
            del texts

            results = pool.map(_clean_and_stem_batch, batches)
            del batches

            # Unzip the (cleaned, stemmed) pairs from each worker
            cleaned_texts = [t for cleaned, _ in results for t in cleaned]
            stemmed_texts = [t for _, stemmed in results for t in stemmed]
            del results

            # ── Write cleaned CSV + tokens ────────────────────────────────
            out_chunk = chunk[["content"] + meta_cols].copy()
            out_chunk["tokens"] = cleaned_texts
            out_chunk.to_csv(out_csv, mode="a", header=False, index=False)

            with open(out_tokens_txt, "a", encoding="utf-8", buffering=1 << 20) as f:
                _write_tokens_streaming(cleaned_texts, f)

            # ── Write stemmed CSV + tokens ────────────────────────────────
            out_stem_chunk = chunk[["content"] + meta_cols].copy()
            out_stem_chunk["tokens_stemmed"] = stemmed_texts
            out_stem_chunk.to_csv(out_stemmed_csv, mode="a", header=False, index=False)

            with open(out_stemmed_tokens_txt, "a", encoding="utf-8", buffering=1 << 20) as f:
                _write_tokens_streaming(stemmed_texts, f)

            del chunk, out_chunk, out_stem_chunk

            # ── Update counters via generator — no flat list ──────────────
            counter_raw.update(tok for t in cleaned_texts for tok in t.split())
            counter_stemmed.update(tok for t in stemmed_texts for tok in t.split())
            del cleaned_texts, stemmed_texts

            # ── Flush counters to disk periodically ───────────────────────
            if chunk_idx % flush_every == 0:
                flush_raw_idx  += 1
                flush_stem_idx += 1
                _flush_counter(counter_raw,     flush_raw_dir,  flush_raw_idx)
                _flush_counter(counter_stemmed, flush_stem_dir, flush_stem_idx)

            current_ram = _mem_mb()
            if current_ram > max_ram_mb:
                print(f"\n  ⚠ RAM {current_ram:.0f}MB — force flushing counters")
                flush_raw_idx  += 1
                flush_stem_idx += 1
                _flush_counter(counter_raw,     flush_raw_dir,  flush_raw_idx)
                _flush_counter(counter_stemmed, flush_stem_dir, flush_stem_idx)

            elapsed = time.perf_counter() - start
            _print_progress(chunk_idx, total_chunks, elapsed, label)

    # Flush remainders
    if counter_raw:
        flush_raw_idx += 1
        _flush_counter(counter_raw, flush_raw_dir, flush_raw_idx)
    if counter_stemmed:
        flush_stem_idx += 1
        _flush_counter(counter_stemmed, flush_stem_dir, flush_stem_idx)

    final_raw     = _merge_counter_flushes(flush_raw_dir)
    final_stemmed = _merge_counter_flushes(flush_stem_dir)

    total_elapsed = time.perf_counter() - start
    print(
        f"[{label}] ✓ Done in {_format_time(total_elapsed)} "
        f"| {total_rows / total_elapsed:,.0f} rows/s\n"
    )
    return {"raw": final_raw, "stemmed": final_stemmed}


# ── Stats reporting ───────────────────────────────────────────────────────────
def print_comparison(label: str, raw: collections.Counter, stemmed: collections.Counter):
    raw_total     = sum(raw.values())
    stemmed_total = sum(stemmed.values())
    pruned_tokens = raw_total - stemmed_total
    pruned_types  = len(raw) - len(stemmed)

    print(f"\n{'═'*60}")
    print(f"  {label} — Before / After Comparison")
    print(f"{'═'*60}")
    print(f"  {'Metric':<28} {'Before':>12} {'After':>12} {'Δ':>10}")
    print(f"  {'─'*60}")
    print(f"  {'Total tokens':<28} {raw_total:>12,} {stemmed_total:>12,} {pruned_tokens:>+10,}")
    print(f"  {'Unique tokens':<28} {len(raw):>12,} {len(stemmed):>12,} {pruned_types:>+10,}")
    print(f"  {'Reduction (tokens)':<28} {'':>12} {(1 - stemmed_total/raw_total)*100:>11.1f}%")
    print(f"  {'Reduction (vocab)':<28} {'':>12} {(1 - len(stemmed)/len(raw))*100:>11.1f}%")
    print(f"\n  {'Top 10 Before':<30}  {'Top 10 After'}")
    print(f"  {'─'*60}")
    raw_top    = raw.most_common(10)
    stem_top   = stemmed.most_common(10)
    for i in range(10):
        r_tok, r_cnt = raw_top[i]
        s_tok, s_cnt = stem_top[i]
        print(f"  {i+1:>2}. {r_tok:<20} {r_cnt:>8,}   {s_tok:<20} {s_cnt:>8,}")
    print()


# ── Visualisation ─────────────────────────────────────────────────────────────
def _plot_top_n(ax, counts, title, color, top_n):
    """Fill-under line plot for a rank-frequency distribution of top_n tokens."""
    ranks = range(1, len(counts) + 1)
    ax.plot(ranks, counts, color=color, linewidth=0.8)
    ax.fill_between(ranks, counts, alpha=0.3, color=color)
    ax.set_xlim(1, len(counts))
    ax.set_ylim(0, counts[0] * 1.05)
    ax.set_title(title)
    ax.set_xlabel("Token rank")
    ax.set_ylabel("Frequency")


def _plot_top_100(ax, raw, stemmed, title):
    """Grouped bar chart for the top-100 tokens before vs after."""
    shared = [(tok, raw[tok], stemmed.get(tok, stemmed.get(_STEMMER.stem(tok), 0)))
              for tok, _ in raw.most_common(100)]
    toks       = [t for t, _, _ in shared]
    before_cnt = [b for _, b, _ in shared]
    after_cnt  = [a for _, _, a in shared]
    x = np.arange(len(toks))
    ax.bar(x - 0.2, before_cnt, 0.4, label="Before", color="#4C72B0")
    ax.bar(x + 0.2, after_cnt,  0.4, label="After",  color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(toks, rotation=45, ha="right", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel("Frequency")
    ax.legend()


def build_comparison_charts(results: dict, label: str, out_path: str):
    """
    2×3 grid per dataset:
      Row 1 — Top 10000 tokens (raw | stemmed | top-100 overlay)
      Row 2 — Vocabulary size pie | Token reduction pie | Rank-frequency log-log

    Also saves individual charts for top-10000 (before/after) and top-100.
    """
    raw     = results["raw"]
    stemmed = results["stemmed"]

    TOP_N = 10000

    raw_top    = raw.most_common(TOP_N)
    stem_top   = stemmed.most_common(TOP_N)
    raw_counts  = [c for _, c in raw_top]
    stem_counts = [c for _, c in stem_top]

    # ── Derive individual output paths from the main out_path ─────────────
    base, ext = os.path.splitext(out_path)
    path_top10k_before = f"{base}_top10000_before{ext}"
    path_top10k_after  = f"{base}_top10000_after{ext}"
    path_top100        = f"{base}_top100{ext}"

    # ── Individual: Top-10000 Before ──────────────────────────────────────
    fig_a, ax_a = plt.subplots(figsize=(12, 5))
    fig_a.suptitle(f"{label} — Top {TOP_N} Tokens Before Preprocessing", fontsize=13)
    _plot_top_n(ax_a, raw_counts, f"Top {TOP_N} Tokens — Before", "#4C72B0", TOP_N)
    fig_a.savefig(path_top10k_before, dpi=150, bbox_inches="tight")
    plt.close(fig_a)
    print(f"Chart saved → {path_top10k_before}")

    # ── Individual: Top-10000 After ───────────────────────────────────────
    fig_b, ax_b = plt.subplots(figsize=(12, 5))
    fig_b.suptitle(f"{label} — Top {TOP_N} Tokens After Preprocessing", fontsize=13)
    _plot_top_n(ax_b, stem_counts, f"Top {TOP_N} Tokens — After", "#DD8452", TOP_N)
    fig_b.savefig(path_top10k_after, dpi=150, bbox_inches="tight")
    plt.close(fig_b)
    print(f"Chart saved → {path_top10k_after}")

    # ── Individual: Top-100 Before vs After ───────────────────────────────
    fig_c, ax_c = plt.subplots(figsize=(18, 6))
    fig_c.suptitle(f"{label} — Top 100 Token Frequency Before vs After", fontsize=13)
    _plot_top_100(ax_c, raw, stemmed, "Top 100 Token Frequency — Before vs After")
    fig_c.savefig(path_top100, dpi=150, bbox_inches="tight")
    plt.close(fig_c)
    print(f"Chart saved → {path_top100}")

    # ── Combined 2×3 grid ─────────────────────────────────────────────────
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(f"{label} — Stemming & Stopword Pruning Comparison", fontsize=15, y=1.01)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # [0,0] Top-N raw
    ax00 = fig.add_subplot(gs[0, 0])
    _plot_top_n(ax00, raw_counts, f"Top {TOP_N} Tokens — Before", "#4C72B0", TOP_N)

    # [0,1] Top-N stemmed
    ax01 = fig.add_subplot(gs[0, 1])
    _plot_top_n(ax01, stem_counts, f"Top {TOP_N} Tokens — After", "#DD8452", TOP_N)

    # [0,2] Top-100 before vs after
    ax02 = fig.add_subplot(gs[0, 2])
    _plot_top_100(ax02, raw, stemmed, "Top 100 Token Frequency — Before vs After")

    # [1,0] Vocab reduction pie
    ax10 = fig.add_subplot(gs[1, 0])
    kept    = len(stemmed)
    removed = len(raw) - kept
    ax10.pie(
        [kept, removed],
        labels=[f"Kept\n{kept:,}", f"Removed\n{removed:,}"],
        colors=["#4C72B0", "#c44e52"],
        autopct="%1.1f%%",
        startangle=90,
    )
    ax10.set_title("Vocabulary Size Reduction")

    # [1,1] Token count reduction pie
    ax11 = fig.add_subplot(gs[1, 1])
    raw_total     = sum(raw.values())
    stemmed_total = sum(stemmed.values())
    kept_tok    = stemmed_total
    removed_tok = raw_total - stemmed_total
    ax11.pie(
        [kept_tok, removed_tok],
        labels=[f"Kept\n{kept_tok:,}", f"Removed\n{removed_tok:,}"],
        colors=["#DD8452", "#c44e52"],
        autopct="%1.1f%%",
        startangle=90,
    )
    ax11.set_title("Total Token Count Reduction")

    # [1,2] Rank-frequency log-log (Zipf)
    ax12 = fig.add_subplot(gs[1, 2])
    raw_freqs  = sorted(raw.values(),     reverse=True)[:50_000]
    stem_freqs = sorted(stemmed.values(), reverse=True)[:50_000]
    ax12.loglog(range(1, len(raw_freqs)  + 1), raw_freqs,  color="#4C72B0", label="Before", alpha=0.8)
    ax12.loglog(range(1, len(stem_freqs) + 1), stem_freqs, color="#DD8452", label="After",  alpha=0.8)
    ax12.set_title("Rank-Frequency (Zipf) Distribution")
    ax12.set_xlabel("Rank (log)")
    ax12.set_ylabel("Frequency (log)")
    ax12.legend()

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Chart saved → {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample_results = process_dataset_chunked(
        input_csv              = "Data/news_sample.csv",
        out_csv                = "Data/cleaned_sample.csv",
        out_tokens_txt         = "Data/cleaned_sample_tokens.txt",
        out_stemmed_csv        = "Data/stemmed_sample.csv",
        out_stemmed_tokens_txt = "Data/stemmed_sample_tokens.txt",
        chunksize              = 5_000,
        flush_every            = 20,
        label                  = "Sample",
    )

    million_results = process_dataset_chunked(
        input_csv              = "Data/995,000_rows.csv",
        out_csv                = "Data/cleaned_1m.csv",
        out_tokens_txt         = "Data/cleaned_1m_tokens.txt",
        out_stemmed_csv        = "Data/stemmed_1m.csv",
        out_stemmed_tokens_txt = "Data/stemmed_1m_tokens.txt",
        chunksize              = 20_000,
        flush_every            = 10,
        max_ram_mb             = 4_000,
        label                  = "1M rows",
    )

    # ── Console stats ─────────────────────────────────────────────────────
    print_comparison("Sample",  sample_results["raw"],  sample_results["stemmed"])
    print_comparison("1M rows", million_results["raw"], million_results["stemmed"])

    # ── Comparison charts ─────────────────────────────────────────────────
    build_comparison_charts(sample_results,  "Sample",  "Data/comparison_sample.png")
    build_comparison_charts(million_results, "1M rows", "Data/comparison_1m.png")

    train, val, test = temporal_stratified_split()
