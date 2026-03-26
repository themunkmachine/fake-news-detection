"""
ingest_data.py
--------------
Ingests a raw news CSV (including the 29GB variant) using DuckDB,
handles multiline article bodies and malformed rows, then writes
deterministic 80/10/10 train/val/test parquet splits.

Usage:
    python ingest_data.py                          # uses defaults
    python ingest_data.py --input path/to/file.csv --output Data/splits
    python ingest_data.py --split 70 15 15         # custom split ratios
"""

import argparse
import logging
import os
import sys
import time
import duckdb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_INPUT   = "Data/995,000_rows.csv"
DEFAULT_OUTPUT  = "Data/data.parquet"
DEFAULT_SPLIT   = (80, 10, 10)   # train / val / test  (must sum to 100)
MEMORY_LIMIT    = "8GB"
THREADS         = 4
COMPRESSION     = "zstd"
ROW_GROUP_SIZE  = 100_000
# ──────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CSV → partitioned parquet splits via DuckDB")
    p.add_argument("--input",  default=DEFAULT_INPUT,  help="Path to source CSV file")
    p.add_argument("--output", default=DEFAULT_OUTPUT, help="Root output directory for parquet splits")
    p.add_argument("--split",  nargs=3, type=int, metavar=("TRAIN", "VAL", "TEST"),
                   default=list(DEFAULT_SPLIT),
                   help="Integer percentages for train/val/test (must sum to 100)")
    p.add_argument("--memory", default=MEMORY_LIMIT, help="DuckDB memory cap (e.g. 8GB)")
    p.add_argument("--threads", type=int, default=THREADS, help="DuckDB thread count")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing parquet output")
    return p.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not os.path.isfile(args.input):
        log.error("Input file not found: %s", args.input)
        sys.exit(1)
    if sum(args.split) != 100:
        log.error("Split ratios must sum to 100, got %d", sum(args.split))
        sys.exit(1)
    for split_name in ("train", "val", "test"):
        out_dir = os.path.join(args.output, split_name)
        if os.path.exists(out_dir) and not args.overwrite:
            log.error(
                "Output directory already exists: %s  (use --overwrite to replace)", out_dir
            )
            sys.exit(1)


def make_dirs(output_root: str) -> dict[str, str]:
    paths = {}
    for split in ("train", "val", "test"):
        path = os.path.join(output_root, split)
        os.makedirs(path, exist_ok=True)
        paths[split] = path
    return paths


def build_hash_condition(split_name: str, train_pct: int, val_pct: int) -> str:
    test_start = train_pct + val_pct
    if split_name == "train":
        return f"(abs(hash(rowid)) % 100) < {train_pct}"
    elif split_name == "val":
        return f"(abs(hash(rowid)) % 100) >= {train_pct} AND (abs(hash(rowid)) % 100) < {test_start}"
    else:
        return f"(abs(hash(rowid)) % 100) >= {test_start}"


def ingest_csv(con: duckdb.DuckDBPyConnection, csv_path: str) -> int:
    """Load CSV into DuckDB in-memory table. Returns row count."""
    log.info("Reading CSV: %s  (parallel=false for multiline quoted fields)", csv_path)
    t0 = time.time()
    con.execute("""
        CREATE TABLE news AS
        SELECT
            *,
            gen_random_uuid()::VARCHAR AS rowid
        FROM read_csv(
            ?,
            auto_detect    = TRUE,
            sample_size    = -1,
            ignore_errors  = TRUE,
            parallel       = FALSE
        )
    """, [csv_path])
    count = con.execute("SELECT COUNT(*) FROM news").fetchone()[0]
    elapsed = time.time() - t0
    log.info("Loaded %s rows in %.1fs", f"{count:,}", elapsed)
    return count


def write_splits(
    con: duckdb.DuckDBPyConnection,
    paths: dict[str, str],
    train_pct: int,
    val_pct: int,
) -> None:
    for split_name, out_path in paths.items():
        condition = build_hash_condition(split_name, train_pct, val_pct)
        log.info("Writing %-5s → %s", split_name, out_path)
        t0 = time.time()
        con.execute(f"""
            COPY (
                SELECT * EXCLUDE (rowid)
                FROM news
                WHERE {condition}
            )
            TO '{out_path}'
            (
                FORMAT         parquet,
                COMPRESSION    {COMPRESSION},
                PER_THREAD_OUTPUT TRUE,
                ROW_GROUP_SIZE {ROW_GROUP_SIZE}
            )
        """)
        written = con.execute(
            f"SELECT COUNT(*) FROM news WHERE {condition}"
        ).fetchone()[0]
        elapsed = time.time() - t0
        log.info("  └─ %s rows written in %.1fs", f"{written:,}", elapsed)


def print_summary(con: duckdb.DuckDBPyConnection, paths: dict[str, str],
                  train_pct: int, val_pct: int, total: int) -> None:
    log.info("─" * 52)
    log.info("Split summary (total: %s rows)", f"{total:,}")
    for split_name, out_path in paths.items():
        condition = build_hash_condition(split_name, train_pct, val_pct)
        n = con.execute(f"SELECT COUNT(*) FROM news WHERE {condition}").fetchone()[0]
        pct = 100 * n / total if total else 0
        size_mb = sum(
            os.path.getsize(os.path.join(out_path, f))
            for f in os.listdir(out_path)
            if f.endswith(".parquet")
        ) / 1e6
        log.info("  %-6s  %s rows  (%.1f%%)  %.1f MB on disk", split_name, f"{n:,}", pct, size_mb)
    log.info("─" * 52)


def main() -> None:
    args = parse_args()
    validate_args(args)

    train_pct, val_pct, _ = args.split
    paths = make_dirs(args.output)

    log.info("DuckDB config: memory=%s  threads=%d", args.memory, args.threads)
    con = duckdb.connect(config={
        "memory_limit": args.memory,
        "threads":      args.threads,
    })

    total = ingest_csv(con, args.input)
    write_splits(con, paths, train_pct, val_pct)
    print_summary(con, paths, train_pct, val_pct, total)
    con.close()
    log.info("Done. Load splits with: dd.read_parquet('%s/<split>/')", args.output)


if __name__ == "__main__":
    main()
