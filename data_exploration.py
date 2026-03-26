import pandas as pd
import numpy as np
import os
import re
import sys
import time
import warnings
import collections
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_FILE  = "Data/995,000_rows.csv"
REPORT_DIR  = "Data/exploration_csv"
CHUNKSIZE   = 10_000
TOP_N       = 20

os.makedirs(REPORT_DIR, exist_ok=True)

DATETIME_COLS = ["scraped_at", "inserted_at", "updated_at"]
TEXT_COLS     = ["content", "title", "summary", "meta_description"]
CATEGORICAL   = ["type", "domain", "authors", "tags", "keywords"]

RE_TIMESTAMP = re.compile(r'^\d{4}-\d{2}-\d{2}')
RE_URL       = re.compile(r'https?://')
RE_EMAIL     = re.compile(r'[\w.+\-]+@[\w\-]+\.[\w.]+')


# ─────────────────────────────────────────────────────────────────────────────
# PASS 1 — Streaming scan
# ─────────────────────────────────────────────────────────────────────────────
def streaming_scan(filepath: str) -> dict:
    print(f"\n{'═'*65}")
    print(f"  PASS 1 — Streaming scan")
    print(f"{'═'*65}")

    total_rows         = 0
    null_per_col       = collections.defaultdict(int)
    empty_per_col      = collections.defaultdict(int)
    type_counter       = collections.Counter()
    domain_counter     = collections.Counter()
    author_counter     = collections.Counter()
    url_counter        = collections.Counter()
    id_set             = set()
    duplicate_ids      = 0
    content_lengths    = []
    title_lengths      = []
    word_counts        = []
    temporal           = {c: [] for c in DATETIME_COLS}
    url_has_http       = 0
    url_malformed      = 0
    content_has_url    = 0
    content_has_email  = 0
    chunk_row_counts   = []

    # ── Per-type accumulators ─────────────────────────────────────────────
    type_content_lengths = collections.defaultdict(list)
    type_word_counts     = collections.defaultdict(list)
    type_title_lengths   = collections.defaultdict(list)
    type_domain_counter  = collections.defaultdict(collections.Counter)
    type_null_content    = collections.defaultdict(int)
    type_null_title      = collections.defaultdict(int)
    type_has_url         = collections.defaultdict(int)
    type_has_email       = collections.defaultdict(int)
    type_temporal        = collections.defaultdict(list)

    # ── Domain × type and Author × type ──────────────────────────────────
    domain_type_counter = collections.defaultdict(collections.Counter)
    author_type_counter = collections.defaultdict(collections.Counter)

    start = time.perf_counter()

    for chunk_idx, chunk in enumerate(
        pd.read_csv(
            filepath,
            chunksize=CHUNKSIZE,
            low_memory=False,
            dtype={"Unnamed: 0": str, "id": str},
        ),
        start=1,
    ):
        chunk_row_counts.append(len(chunk))
        total_rows += len(chunk)

        # ── Null / empty per column ───────────────────────────────────────
        for col in chunk.columns:
            null_per_col[col]  += int(chunk[col].isna().sum())
            empty_per_col[col] += int(
                (chunk[col].fillna("").astype(str).str.strip() == "").sum()
            )

        # ── Categorical distributions ─────────────────────────────────────
        if "type" in chunk.columns:
            type_counter.update(chunk["type"].dropna().str.strip().tolist())
        if "domain" in chunk.columns:
            domain_counter.update(chunk["domain"].dropna().str.strip().tolist())
        if "authors" in chunk.columns:
            author_counter.update(chunk["authors"].dropna().str.strip().tolist())

        # ── Duplicate IDs ─────────────────────────────────────────────────
        if "id" in chunk.columns:
            for i in chunk["id"].dropna().tolist():
                if i in id_set:
                    duplicate_ids += 1
                else:
                    id_set.add(i)

        # ── URL quality ───────────────────────────────────────────────────
        if "url" in chunk.columns:
            url_counter.update(chunk["url"].dropna().tolist())
            url_has_http  += int(chunk["url"].dropna().str.startswith("http").sum())
            url_malformed += int((~chunk["url"].dropna().str.startswith("http")).sum())

        # ── Content quality ───────────────────────────────────────────────
        if "content" in chunk.columns:
            content = chunk["content"].dropna().astype(str)
            sampled = content.iloc[::5]
            content_lengths.extend(sampled.str.len().tolist())
            word_counts.extend(sampled.str.split().str.len().tolist())
            content_has_url   += int(content.str.contains(RE_URL).sum())
            content_has_email += int(content.str.contains(RE_EMAIL).sum())

        if "title" in chunk.columns:
            title_lengths.extend(
                chunk["title"].dropna().astype(str).str.len().iloc[::5].tolist()
            )

        # ── Temporal ──────────────────────────────────────────────────────
        for col in DATETIME_COLS:
            if col in chunk.columns:
                parsed = pd.to_datetime(chunk[col], errors="coerce", utc=True)
                parsed = parsed.dt.tz_localize(None)
                valid  = parsed.dropna()
                if len(valid):
                    temporal[col].extend(valid.tolist())

        # ── Per-type stats ────────────────────────────────────────────────
        if "type" in chunk.columns:
            cdf = chunk.copy()
            cdf["_type"] = cdf["type"].fillna("unknown").str.strip()
            cdf = cdf[~cdf["_type"].str.match(r'^\d{4}-\d{2}-\d{2}')]

            for art_type, grp in cdf.groupby("_type", sort=False):

                if "content" in grp.columns:
                    s_grp = grp["content"].dropna().astype(str).iloc[::5]
                    type_content_lengths[art_type].extend(s_grp.str.len().tolist())
                    type_word_counts[art_type].extend(
                        s_grp.str.split().str.len().tolist()
                    )
                    type_null_content[art_type] += int(grp["content"].isna().sum())
                    type_has_url[art_type]   += int(
                        grp["content"].dropna().astype(str).str.contains(RE_URL).sum()
                    )
                    type_has_email[art_type] += int(
                        grp["content"].dropna().astype(str).str.contains(RE_EMAIL).sum()
                    )

                if "title" in grp.columns:
                    type_title_lengths[art_type].extend(
                        grp["title"].dropna().astype(str).str.len().iloc[::5].tolist()
                    )
                    type_null_title[art_type] += int(grp["title"].isna().sum())

                if "domain" in grp.columns:
                    type_domain_counter[art_type].update(
                        grp["domain"].dropna().str.strip().tolist()
                    )
                    # Domain × type
                    for domain in grp["domain"].dropna().str.strip():
                        domain_type_counter[domain][art_type] += 1

                if "authors" in grp.columns:
                    # Author × type
                    for author in grp["authors"].dropna().str.strip():
                        if author:
                            author_type_counter[author][art_type] += 1

                if "scraped_at" in grp.columns:
                    parsed = pd.to_datetime(
                        grp["scraped_at"], errors="coerce", utc=True
                    ).dt.tz_localize(None).dropna()
                    if len(parsed):
                        type_temporal[art_type].extend(parsed.tolist())

        elapsed = time.perf_counter() - start
        print(
            f"\r  Chunk {chunk_idx:>4} | {total_rows:>10,} rows | {elapsed:.1f}s",
            end="", flush=True,
        )

    print(f"\n  ✓ Done in {time.perf_counter() - start:.1f}s\n")

    return {
        "total_rows":             total_rows,
        "null_per_col":           dict(null_per_col),
        "empty_per_col":          dict(empty_per_col),
        "type_counter":           type_counter,
        "domain_counter":         domain_counter,
        "author_counter":         author_counter,
        "url_counter":            url_counter,
        "duplicate_ids":          duplicate_ids,
        "total_ids":              len(id_set),
        "content_lengths":        content_lengths,
        "title_lengths":          title_lengths,
        "word_counts":            word_counts,
        "temporal":               temporal,
        "url_has_http":           url_has_http,
        "url_malformed":          url_malformed,
        "content_has_url":        content_has_url,
        "content_has_email":      content_has_email,
        "chunk_row_counts":       chunk_row_counts,
        "type_content_lengths":   dict(type_content_lengths),
        "type_word_counts":       dict(type_word_counts),
        "type_title_lengths":     dict(type_title_lengths),
        "type_domain_counter":    dict(type_domain_counter),
        "type_null_content":      dict(type_null_content),
        "type_null_title":        dict(type_null_title),
        "type_has_url":           dict(type_has_url),
        "type_has_email":         dict(type_has_email),
        "type_temporal":          dict(type_temporal),
        "domain_type_counter":    dict(domain_type_counter),
        "author_type_counter":    dict(author_type_counter),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CONSOLE REPORT
# ─────────────────────────────────────────────────────────────────────────────
def print_report(scan: dict, columns: list):
    n         = scan["total_rows"]
    cl        = np.array(scan["content_lengths"])
    tl        = np.array(scan["title_lengths"])
    wc        = np.array(scan["word_counts"])
    dup_urls  = sum(1 for c in scan["url_counter"].values() if c > 1)
    dup_url_n = sum(c - 1 for c in scan["url_counter"].values() if c > 1)

    def pct(x): return x / n * 100 if n else 0

    clean_types = sorted([
        t for t in scan["type_counter"].keys()
        if not RE_TIMESTAMP.match(str(t))
    ])

    print(f"\n{'═'*65}")
    print(f"  DATA EXPLORATION REPORT — {Path(INPUT_FILE).name}")
    print(f"{'═'*65}")

    # ── Schema ────────────────────────────────────────────────────────────
    print(f"\n  ── Schema ──")
    print(f"  {'Total rows':<40} {n:>12,}")
    print(f"  {'Total columns':<40} {len(columns):>12,}")
    print(f"  Columns: {', '.join(columns)}")

    # ── Missing & empty ───────────────────────────────────────────────────
    print(f"\n  ── Missing & Empty Data (per column) ──")
    print(f"  {'Column':<22} {'Null':>10} {'Null%':>7}  {'Empty':>10} {'Empty%':>7}  Status")
    print(f"  {'─'*75}")
    for col in columns:
        nc   = scan["null_per_col"].get(col, 0)
        ec   = scan["empty_per_col"].get(col, 0)
        np_  = pct(nc)
        flag = "⚠ DROP"  if np_ == 100 else \
               "⚠ HIGH"  if np_ > 50   else \
               "△ MED"   if np_ > 10   else ""
        print(f"  {col:<22} {nc:>10,} {np_:>6.1f}%  {ec:>10,} {pct(ec):>6.1f}%  {flag}")

    # ── Duplicates ────────────────────────────────────────────────────────
    print(f"\n  ── Duplicates ──")
    print(f"  {'Duplicate IDs':<40} {scan['duplicate_ids']:>12,}  ({pct(scan['duplicate_ids']):.2f}%)")
    print(f"  {'Unique IDs':<40} {scan['total_ids']:>12,}")
    print(f"  {'Duplicate URLs (unique)':<40} {dup_urls:>12,}")
    print(f"  {'Duplicate URL occurrences':<40} {dup_url_n:>12,}  ({pct(dup_url_n):.2f}%)")

    # ── Article type distribution ─────────────────────────────────────────
    print(f"\n  ── Article Type Distribution ──")
    corrupted_types = []
    for label, cnt in scan["type_counter"].most_common():
        if RE_TIMESTAMP.match(str(label)):
            corrupted_types.append((label, cnt))
            continue
        print(f"  {label:<30} {cnt:>8,}  ({pct(cnt):.1f}%)")
    if corrupted_types:
        print(f"\n  ⚠ Corrupted rows (timestamp in 'type'):")
        for label, cnt in corrupted_types:
            print(f"    {label!r}  count={cnt}")

    # ── Per-type deep analysis ────────────────────────────────────────────
    print(f"\n  ── Per-Type Deep Analysis ──")

    print(f"\n  Content length (chars) by type:")
    print(f"  {'Type':<18} {'Count':>8} {'Mean':>8} {'Median':>8} "
          f"{'Min':>7} {'Max':>8} {'p5':>7} {'p95':>8}")
    print(f"  {'─'*72}")
    for t in sorted(clean_types):
        vals = np.array(scan["type_content_lengths"].get(t, []))
        cnt  = scan["type_counter"].get(t, 0)
        if len(vals):
            print(f"  {t:<18} {cnt:>8,} {np.mean(vals):>8,.0f} {np.median(vals):>8,.0f} "
                  f"{np.min(vals):>7,} {np.max(vals):>8,} "
                  f"{np.percentile(vals,5):>7,.0f} {np.percentile(vals,95):>8,.0f}")
        else:
            print(f"  {t:<18} {cnt:>8,} {'n/a':>8}")

    print(f"\n  Word count by type:")
    print(f"  {'Type':<18} {'Mean':>8} {'Median':>8} {'Min':>7} {'Max':>8}")
    print(f"  {'─'*52}")
    for t in sorted(clean_types):
        vals = np.array(scan["type_word_counts"].get(t, []))
        if len(vals):
            print(f"  {t:<18} {np.mean(vals):>8,.0f} {np.median(vals):>8,.0f} "
                  f"{np.min(vals):>7,} {np.max(vals):>8,}")

    print(f"\n  Title length (chars) by type:")
    print(f"  {'Type':<18} {'Mean':>8} {'Median':>8} {'Short<10':>10} {'Long>200':>10}")
    print(f"  {'─'*52}")
    for t in sorted(clean_types):
        vals = np.array(scan["type_title_lengths"].get(t, []))
        if len(vals):
            short = int(np.sum(vals < 10))
            long_ = int(np.sum(vals > 200))
            print(f"  {t:<18} {np.mean(vals):>8.1f} {np.median(vals):>8.1f} "
                  f"{short:>10,} {long_:>10,}")

    print(f"\n  Data completeness by type (missing content / title):")
    print(f"  {'Type':<18} {'Count':>8} {'No content':>12} {'No title':>10}")
    print(f"  {'─'*52}")
    for t in sorted(clean_types):
        cnt = scan["type_counter"].get(t, 0)
        nc  = scan["type_null_content"].get(t, 0)
        nt  = scan["type_null_title"].get(t, 0)
        if cnt:
            print(f"  {t:<18} {cnt:>8,} {nc:>10,} ({nc/cnt*100:.1f}%)  "
                  f"{nt:>6,} ({nt/cnt*100:.1f}%)")

    print(f"\n  Noise in content body by type (URLs / emails remaining):")
    print(f"  {'Type':<18} {'Has URL':>10} {'URL%':>7} {'Has Email':>11} {'Email%':>8}")
    print(f"  {'─'*58}")
    for t in sorted(clean_types):
        cnt = scan["type_counter"].get(t, 0)
        hu  = scan["type_has_url"].get(t, 0)
        he  = scan["type_has_email"].get(t, 0)
        if cnt:
            print(f"  {t:<18} {hu:>10,} {hu/cnt*100:>6.1f}%  {he:>10,} {he/cnt*100:>7.1f}%")

    print(f"\n  Top 5 domains per type:")
    print(f"  {'─'*60}")
    for t in sorted(clean_types):
        dc = scan["type_domain_counter"].get(t, {})
        if dc:
            top5 = collections.Counter(dc).most_common(5)
            print(f"  {t}:")
            for domain, cnt in top5:
                print(f"    {domain:<38} {cnt:>8,}")

    print(f"\n  Temporal range by type (scraped_at):")
    print(f"  {'Type':<18} {'Earliest':<22} {'Latest':<22} {'Span (days)':>12}")
    print(f"  {'─'*76}")
    for t in sorted(clean_types):
        dates = scan["type_temporal"].get(t, [])
        if dates:
            s    = pd.Series(pd.to_datetime(dates))
            span = (s.max() - s.min()).days
            print(f"  {t:<18} {str(s.min())[:19]:<22} {str(s.max())[:19]:<22} {span:>12,}")

    # ── Top 20 domains × type ─────────────────────────────────────────────
    print(f"\n  ── Top {TOP_N} Domains by Type breakdown ──")
    col_w  = 35
    type_w = 10
    header = f"  {'Domain':<{col_w}}" + \
             "".join(f"{t[:type_w-1]:>{type_w}}" for t in clean_types) + \
             f"{'Total':>{type_w}}"
    print(header)
    print(f"  {'─' * (col_w + type_w * len(clean_types) + type_w)}")
    top20_domains = [d for d, _ in scan["domain_counter"].most_common(TOP_N)]
    for domain in top20_domains:
        tc   = scan["domain_type_counter"].get(domain, {})
        total = sum(tc.values())
        row  = f"  {domain:<{col_w}}"
        row += "".join(f"{tc.get(t, 0):>{type_w},}" for t in clean_types)
        row += f"{total:>{type_w},}"
        print(row)

    # ── Top 20 authors × type ─────────────────────────────────────────────
    print(f"\n  ── Top {TOP_N} Authors by Type breakdown ──")
    header_a = f"  {'Author':<{col_w}}" + \
               "".join(f"{t[:type_w-1]:>{type_w}}" for t in clean_types) + \
               f"{'Total':>{type_w}}"
    print(header_a)
    print(f"  {'─' * (col_w + type_w * len(clean_types) + type_w)}")
    clean_authors = [
        a for a, _ in scan["author_counter"].most_common(TOP_N * 3)
        if a.strip() and not RE_TIMESTAMP.match(a)
    ][:TOP_N]
    for author in clean_authors:
        tc    = scan["author_type_counter"].get(author, {})
        total = sum(tc.values())
        row   = f"  {author[:col_w-1]:<{col_w}}"
        row  += "".join(f"{tc.get(t, 0):>{type_w},}" for t in clean_types)
        row  += f"{total:>{type_w},}"
        print(row)

    # ── Global stats ──────────────────────────────────────────────────────
    print(f"\n  ── Top {TOP_N} Domains (global) ──")
    for domain, cnt in scan["domain_counter"].most_common(TOP_N):
        print(f"  {domain:<40} {cnt:>8,}  ({pct(cnt):.2f}%)")

    print(f"\n  ── URL Quality ──")
    print(f"  {'URLs with http(s)':<40} {scan['url_has_http']:>12,}  ({pct(scan['url_has_http']):.1f}%)")
    print(f"  {'Malformed URLs (no http)':<40} {scan['url_malformed']:>12,}  ({pct(scan['url_malformed']):.1f}%)")

    print(f"\n  ── Content Quality (global) ──")
    if len(cl):
        print(f"  mean: {np.mean(cl):>10,.0f} chars | median: {np.median(cl):>10,.0f} | "
              f"std: {np.std(cl):>10,.0f} | min: {np.min(cl):,} | max: {np.max(cl):,}")
        print(f"  p5:   {np.percentile(cl,5):>10,.0f} chars | p95: {np.percentile(cl,95):>10,.0f}")
    if len(wc):
        print(f"  words — mean: {np.mean(wc):,.0f} | median: {np.median(wc):,.0f} | "
              f"min: {np.min(wc):,} | max: {np.max(wc):,}")
    print(f"  {'Articles with URL in body':<40} {scan['content_has_url']:>12,}  ({pct(scan['content_has_url']):.1f}%)")
    print(f"  {'Articles with email in body':<40} {scan['content_has_email']:>12,}  ({pct(scan['content_has_email']):.1f}%)")

    print(f"\n  ── Title Quality (global) ──")
    if len(tl):
        print(f"  mean: {np.mean(tl):.1f} | median: {np.median(tl):.1f} | "
              f"min: {int(np.min(tl))} | max: {int(np.max(tl))}")
        print(f"  {'Very short titles (<10 chars)':<40} {sum(1 for x in tl if x < 10):>12,}")
        print(f"  {'Suspiciously long titles (>200 chars)':<40} {sum(1 for x in tl if x > 200):>12,}")

    print(f"\n  ── Temporal Stats (global) ──")
    for col, dates in scan["temporal"].items():
        if dates:
            s    = pd.Series(pd.to_datetime(dates))
            span = (s.max() - s.min()).days
            print(f"  {col}: {s.min()} → {s.max()}  ({span} days, "
                  f"{span/365.25:.1f} yrs, {len(s):,} parsed)")
        else:
            print(f"  {col}: no parseable dates")

    print(f"\n  ── Top {TOP_N} Authors (global) ──")
    shown = 0
    for author, cnt in scan["author_counter"].most_common(TOP_N * 3):
        if author.strip() and not RE_TIMESTAMP.match(author):
            print(f"  {author[:50]:<50} {cnt:>8,}")
            shown += 1
            if shown >= TOP_N:
                break

    # ── Action items ──────────────────────────────────────────────────────
    print(f"\n  ── ⚠ Data Quality Action Items ──")
    for col in columns:
        np_ = pct(scan["null_per_col"].get(col, 0))
        if np_ == 100:
            print(f"  DROP   '{col}' — 100% null, no signal")
        elif np_ > 50:
            print(f"  REVIEW '{col}' — {np_:.1f}% null, low coverage")
    if dup_url_n > 0:
        print(f"  DEDUP  {dup_url_n:,} duplicate URL rows before training")
    if corrupted_types:
        print(f"  FIX    {len(corrupted_types)} row(s) with timestamp leaked into 'type'")
    if scan["duplicate_ids"] > 0:
        print(f"  DEDUP  {scan['duplicate_ids']:,} duplicate IDs")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────
def build_charts(scan: dict):
    n  = scan["total_rows"]
    cl = np.array(scan["content_lengths"])
    wc = np.array(scan["word_counts"])

    clean_types = sorted([
        t for t in scan["type_counter"].keys()
        if not RE_TIMESTAMP.match(str(t))
    ])
    cmap   = plt.cm.Set2(np.linspace(0, 1, max(len(clean_types), 1)))
    t_clrs = {t: cmap[i] for i, t in enumerate(clean_types)}
    x      = np.arange(len(clean_types))

    # ── Draw functions ────────────────────────────────────────────────────

    def draw_type_distribution(ax):
        tcnts = [scan["type_counter"][t] for t in clean_types]
        bars  = ax.bar(clean_types, tcnts,
                       color=[t_clrs[t] for t in clean_types], edgecolor="white")
        ax.set_title("Article Type Distribution")
        ax.set_ylabel("Count")
        ax.set_xticklabels(clean_types, rotation=35, ha="right", fontsize=8)
        for bar, v in zip(bars, tcnts):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + n * 0.002,
                    f"{v/n*100:.1f}%", ha="center", fontsize=7)

    def draw_top_domains(ax):
        doms, dcnts = zip(*scan["domain_counter"].most_common(15))
        y = np.arange(len(doms))
        ax.barh(y, dcnts, color="#4C72B0")
        ax.set_yticks(y)
        ax.set_yticklabels(doms, fontsize=8)
        ax.invert_yaxis()
        ax.set_title("Top 15 Domains (global)")
        ax.set_xlabel("Article count")

    def draw_missing_data(ax):
        cols_show  = [c for c in scan["null_per_col"] if c != "Unnamed: 0"]
        null_pcts  = [scan["null_per_col"].get(c, 0) / n * 100 for c in cols_show]
        bar_colors = ["#c44e52" if p == 100 else "#DD8452" if p > 50
                      else "#f0b429" if p > 10 else "#55A868" for p in null_pcts]
        y = np.arange(len(cols_show))
        ax.barh(y, null_pcts, color=bar_colors)
        ax.set_yticks(y)
        ax.set_yticklabels(cols_show, fontsize=8)
        ax.invert_yaxis()
        ax.set_title("Missing Data % per Column")
        ax.set_xlabel("% null")
        for thresh, color in [(50, "red"), (100, "darkred")]:
            ax.axvline(thresh, color=color, linestyle="--", linewidth=0.8, alpha=0.6)

    def draw_content_length_by_type(ax):
        means   = [np.mean(scan["type_content_lengths"].get(t, [0])) for t in clean_types]
        medians = [np.median(scan["type_content_lengths"].get(t, [0])) for t in clean_types]
        ax.bar(x - 0.2, means,   0.4, label="Mean",
               color=[t_clrs[t] for t in clean_types])
        ax.bar(x + 0.2, medians, 0.4, label="Median",
               color=[t_clrs[t] for t in clean_types],
               alpha=0.5, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(clean_types, rotation=35, ha="right", fontsize=8)
        ax.set_title("Content Length by Type (chars)")
        ax.set_ylabel("Characters")
        ax.legend(fontsize=8)

    def draw_word_count_by_type(ax):
        wc_means   = [np.mean(scan["type_word_counts"].get(t, [0])) for t in clean_types]
        wc_medians = [np.median(scan["type_word_counts"].get(t, [0])) for t in clean_types]
        ax.bar(x - 0.2, wc_means,   0.4, label="Mean",
               color=[t_clrs[t] for t in clean_types])
        ax.bar(x + 0.2, wc_medians, 0.4, label="Median",
               color=[t_clrs[t] for t in clean_types],
               alpha=0.5, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(clean_types, rotation=35, ha="right", fontsize=8)
        ax.set_title("Word Count by Type")
        ax.set_ylabel("Words")
        ax.legend(fontsize=8)

    def draw_content_length_boxplot(ax):
        box_data = [
            np.array(scan["type_content_lengths"].get(t, [0]))
            for t in clean_types
        ]
        box_clipped = [
            d[d <= np.percentile(d, 99)] if len(d) > 1 else d
            for d in box_data
        ]
        bp = ax.boxplot(box_clipped, patch_artist=True,
                        notch=False, showfliers=False, widths=0.6)
        for patch, t in zip(bp["boxes"], clean_types):
            patch.set_facecolor(t_clrs[t])
            patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(clean_types) + 1))
        ax.set_xticklabels(clean_types, rotation=35, ha="right", fontsize=8)
        ax.set_title("Content Length Distribution by Type (p99 clipped)")
        ax.set_ylabel("Characters")

    def draw_missing_by_type(ax):
        miss_content = [
            scan["type_null_content"].get(t, 0) /
            max(scan["type_counter"].get(t, 1), 1) * 100
            for t in clean_types
        ]
        miss_title = [
            scan["type_null_title"].get(t, 0) /
            max(scan["type_counter"].get(t, 1), 1) * 100
            for t in clean_types
        ]
        ax.bar(x - 0.2, miss_content, 0.4,
               label="Missing content %", color="#c44e52")
        ax.bar(x + 0.2, miss_title,   0.4,
               label="Missing title %",   color="#DD8452")
        ax.set_xticks(x)
        ax.set_xticklabels(clean_types, rotation=35, ha="right", fontsize=8)
        ax.set_title("Missing Content & Title % by Type")
        ax.set_ylabel("% missing")
        ax.legend(fontsize=8)

    def draw_noise_by_type(ax):
        url_pct   = [scan["type_has_url"].get(t, 0) /
                     max(scan["type_counter"].get(t, 1), 1) * 100
                     for t in clean_types]
        email_pct = [scan["type_has_email"].get(t, 0) /
                     max(scan["type_counter"].get(t, 1), 1) * 100
                     for t in clean_types]
        ax.bar(x - 0.2, url_pct,   0.4,
               label="Has URL in body",   color="#8172B3")
        ax.bar(x + 0.2, email_pct, 0.4,
               label="Has email in body", color="#CCB974")
        ax.set_xticks(x)
        ax.set_xticklabels(clean_types, rotation=35, ha="right", fontsize=8)
        ax.set_title("Noise in Content Body by Type")
        ax.set_ylabel("% articles")
        ax.legend(fontsize=8)

    def draw_temporal_by_type(ax):
        for t in clean_types:
            dates = scan["type_temporal"].get(t, [])
            if len(dates) > 10:
                s     = pd.Series(pd.to_datetime(dates))
                daily = s.dt.to_period("W").value_counts().sort_index()
                ax.plot(range(len(daily)), daily.values,
                        label=t, color=t_clrs[t], linewidth=1.0, alpha=0.8)
        ax.set_title("Scraping Activity per Type (weekly bins)")
        ax.set_xlabel("Week index")
        ax.set_ylabel("Article count")
        ax.legend(fontsize=6, ncol=2)

    def draw_content_length_hist(ax):
        if len(cl):
            clip = np.percentile(cl, 99)
            ax.hist(cl[cl <= clip], bins=60, color="#4C72B0",
                    edgecolor="white", linewidth=0.3)
            ax.axvline(np.mean(cl),   color="red",    linestyle="--",
                       linewidth=1.2, label=f"Mean {np.mean(cl):,.0f}")
            ax.axvline(np.median(cl), color="orange", linestyle="--",
                       linewidth=1.2, label=f"Median {np.median(cl):,.0f}")
            ax.set_title("Content Length Global (chars, p99 clipped)")
            ax.set_xlabel("Characters")
            ax.set_ylabel("Count")
            ax.legend(fontsize=8)

    def draw_word_count_hist(ax):
        if len(wc):
            clip = np.percentile(wc, 99)
            ax.hist(wc[wc <= clip], bins=60, color="#DD8452",
                    edgecolor="white", linewidth=0.3)
            ax.axvline(np.mean(wc), color="red", linestyle="--",
                       linewidth=1.2, label=f"Mean {np.mean(wc):,.0f}")
            ax.set_title("Word Count Global (p99 clipped)")
            ax.set_xlabel("Words")
            ax.set_ylabel("Count")
            ax.legend(fontsize=8)

    def draw_chunk_density(ax):
        ax.plot(scan["chunk_row_counts"], color="#C44E52", linewidth=1.2)
        ax.axhline(np.mean(scan["chunk_row_counts"]), color="black",
                   linestyle="--", linewidth=0.8,
                   label=f"Mean {np.mean(scan['chunk_row_counts']):,.0f}")
        ax.set_title("Rows per Chunk (Data Density)")
        ax.set_xlabel("Chunk index")
        ax.set_ylabel("Row count")
        ax.legend(fontsize=8)

    def draw_domains_by_type(ax):
        top20_domains = [d for d, _ in scan["domain_counter"].most_common(TOP_N)]
        bottoms       = np.zeros(len(top20_domains))
        for t in clean_types:
            vals = [
                scan["domain_type_counter"].get(d, {}).get(t, 0)
                for d in top20_domains
            ]
            ax.barh(range(len(top20_domains)), vals, left=bottoms,
                    label=t, color=t_clrs[t], edgecolor="white", linewidth=0.3)
            bottoms += np.array(vals, dtype=float)
        ax.set_yticks(range(len(top20_domains)))
        ax.set_yticklabels(top20_domains, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"Top {TOP_N} Domains — Article Type Breakdown")
        ax.set_xlabel("Article count")
        ax.legend(fontsize=7, loc="lower right", ncol=2)

    def draw_authors_by_type(ax):
        clean_authors = [
            a for a, _ in scan["author_counter"].most_common(TOP_N * 3)
            if a.strip() and not RE_TIMESTAMP.match(a)
        ][:TOP_N]
        bottoms = np.zeros(len(clean_authors))
        for t in clean_types:
            vals = [
                scan["author_type_counter"].get(a, {}).get(t, 0)
                for a in clean_authors
            ]
            ax.barh(range(len(clean_authors)), vals, left=bottoms,
                    label=t, color=t_clrs[t], edgecolor="white", linewidth=0.3)
            bottoms += np.array(vals, dtype=float)
        ax.set_yticks(range(len(clean_authors)))
        ax.set_yticklabels([a[:35] for a in clean_authors], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"Top {TOP_N} Authors — Article Type Breakdown")
        ax.set_xlabel("Article count")
        ax.legend(fontsize=7, loc="lower right", ncol=2)

    # ── Chart registry ────────────────────────────────────────────────────
    charts = [
        (draw_type_distribution,      "01_type_distribution"),
        (draw_top_domains,            "02_top_domains"),
        (draw_missing_data,           "03_missing_data"),
        (draw_content_length_by_type, "04_content_length_by_type"),
        (draw_word_count_by_type,     "05_word_count_by_type"),
        (draw_content_length_boxplot, "06_content_length_boxplot"),
        (draw_missing_by_type,        "07_missing_by_type"),
        (draw_noise_by_type,          "08_noise_by_type"),
        (draw_temporal_by_type,       "09_temporal_by_type"),
        (draw_content_length_hist,    "10_content_length_hist"),
        (draw_word_count_hist,        "11_word_count_hist"),
        (draw_chunk_density,          "12_chunk_density"),
        (draw_domains_by_type,        "13_domains_by_type"),
        (draw_authors_by_type,        "14_authors_by_type"),
    ]

    # ── Individual exports ────────────────────────────────────────────────
    individual_dir = os.path.join(REPORT_DIR, "charts")
    os.makedirs(individual_dir, exist_ok=True)

    print("\n  Saving individual charts...")
    for draw_fn, stem in charts:
        fig_s, ax_s = plt.subplots(figsize=(10, 7))
        draw_fn(ax_s)
        fig_s.tight_layout()
        out = os.path.join(individual_dir, f"{stem}.png")
        fig_s.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig_s)
        print(f"    → {out}")

    # ── Combined 5×3 grid ─────────────────────────────────────────────────
    fig_grid = plt.figure(figsize=(24, 32))
    fig_grid.suptitle(
        f"News CSV — Data Exploration: {Path(INPUT_FILE).name}",
        fontsize=15, y=1.005,
    )
    gs = gridspec.GridSpec(5, 3, figure=fig_grid, hspace=0.55, wspace=0.4)

    positions = [
        gs[0, 0], gs[0, 1], gs[0, 2],
        gs[1, 0], gs[1, 1], gs[1, 2],
        gs[2, 0], gs[2, 1], gs[2, 2],
        gs[3, 0], gs[3, 1], gs[3, 2],
        gs[4, 0], gs[4, 1],
    ]

    for (draw_fn, _), pos in zip(charts, positions):
        ax = fig_grid.add_subplot(pos)
        draw_fn(ax)

    combined_path = os.path.join(REPORT_DIR, "exploration_csv_report.png")
    fig_grid.savefig(combined_path, dpi=150, bbox_inches="tight")
    plt.close(fig_grid)

    print(f"\n  Combined chart    → {combined_path}")
    print(f"  Individual charts → {individual_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# Tee — stdout + file simultaneously
# ─────────────────────────────────────────────────────────────────────────────
class _Tee:
    def __init__(self, *files): self.files = files
    def write(self, obj):
        for f in self.files:
            try: f.write(obj)
            except ValueError: pass
    def flush(self):
        for f in self.files:
            try: f.flush()
            except ValueError: pass


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    columns = pd.read_csv(INPUT_FILE, nrows=0).columns.tolist()

    scan = streaming_scan(INPUT_FILE)

    report_path = os.path.join(REPORT_DIR, "exploration_csv_report.txt")
    old_stdout  = sys.stdout
    report_file = open(report_path, "w", encoding="utf-8")
    sys.stdout  = _Tee(old_stdout, report_file)
    print_report(scan, columns)
    sys.stdout  = old_stdout
    report_file.close()
    print(f"Text report saved → {report_path}")

    build_charts(scan)
