"""
experiment_tracker.py — Lightweight experiment logger.

Usage
-----
    from experiment_tracker import log_experiment

    log_experiment(
        tag     = "saga_2k",
        params  = {"solver": "saga", "max_iter": 2000, "C": 1.0},
        metrics = {"f1_fake": 0.97, "f1_reliable": 0.67, "auc": 0.97},
        files   = ["Data/confusion_simple.png", "Models/lr_simple.pkl"],
    )
"""

import json
import os
import shutil
import subprocess
from datetime import datetime

EXPERIMENTS_DIR = "Experiments"
LOG_FILE        = os.path.join(EXPERIMENTS_DIR, "experiment_log.md")
TXT_LOG         = os.path.join(EXPERIMENTS_DIR, "experiment_log.txt")
JSON_LOG        = os.path.join(EXPERIMENTS_DIR, "experiment_log.json")

# Metrics shown in the summary table — macro_f1 is the headline number.
# F1-fake and F1-reliable are stored in metrics.json but excluded from tables.
_SHOW_METRICS   = ["macro_f1", "accuracy", "roc_auc", "converged"]
_EXCLUDE_METRICS = {"f1_fake", "f1_reliable", "f1_rel",
                    "delta_f1_fake_vs_bow", "delta_f1_rel_vs_bow",
                    "title_proxy_delta_f1"}  # stored in metrics.json only


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "no-git"


def _run_folder(tag: str) -> str:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M")
    return os.path.join(EXPERIMENTS_DIR, f"{ts}_{tag}")


def already_logged(tag: str) -> bool:
    """Return True if a run with this tag exists in the log."""
    if not os.path.exists(JSON_LOG):
        return False
    with open(JSON_LOG) as f:
        log = json.load(f)
    return any(entry.get("tag") == tag for entry in log)


def log_experiment(
    tag: str,
    params: dict,
    metrics: dict,
    files: list[str] | None = None,
) -> str:
    """
    Save experiment results. Returns the experiment folder path.

    Parameters
    ----------
    tag     : Short identifier, e.g. 'saga_2k'. Must be unique per run.
    params  : Hyperparameters dict, e.g. {"solver": "saga", "max_iter": 2000}.
    metrics : Results dict, e.g. {"f1_fake": 0.97, "auc": 0.97}.
    files   : List of file paths to copy into the experiment folder.
    """
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)

    folder = _run_folder(tag)
    os.makedirs(folder, exist_ok=True)

    # ── Build record ──────────────────────────────────────────────────────────
    record = {
        "tag":       tag,
        "timestamp": datetime.now().isoformat(),
        "git_hash":  _git_hash(),
        "folder":    folder,
        "params":    params,
        "metrics":   metrics,
    }

    # ── Save metrics.json into experiment folder ───────────────────────────────
    with open(os.path.join(folder, "metrics.json"), "w") as f:
        json.dump(record, f, indent=2)

    # ── Copy output files ─────────────────────────────────────────────────────
    for src in (files or []):
        if os.path.exists(src):
            shutil.copy(src, folder)
        else:
            print(f"  [tracker] WARNING: file not found, skipping copy: {src}")

    # ── Append to JSON log ────────────────────────────────────────────────────
    log = []
    if os.path.exists(JSON_LOG):
        with open(JSON_LOG) as f:
            log = json.load(f)
    log.append(record)
    with open(JSON_LOG, "w") as f:
        json.dump(log, f, indent=2)

    # ── Append to markdown + txt tables ──────────────────────────────────────
    _update_markdown(log)
    _update_txt(log)

    print(f"[tracker] Logged → {folder}")
    return folder


def _visible_metrics(metrics: dict) -> dict:
    """Return only the metrics we want shown in summary tables."""
    # Always show macro_f1 first, then anything not in the exclude list
    out = {}
    if "macro_f1" in metrics:
        out["macro_f1"] = metrics["macro_f1"]
    for k, v in metrics.items():
        if k != "macro_f1" and k not in _EXCLUDE_METRICS:
            out[k] = v
    return out


def _update_markdown(log: list[dict]):
    """Rewrite the full markdown table — macro_f1 headline, no per-class F1."""
    all_metric_keys = []
    for entry in log:
        for k in _visible_metrics(entry.get("metrics", {})):
            if k not in all_metric_keys:
                all_metric_keys.append(k)

    param_keys = list(log[0].get("params", {}).keys())
    header_cols = ["tag", "timestamp", "git_hash"] + param_keys + all_metric_keys

    rows = []
    for entry in log:
        row = [
            entry.get("tag", ""),
            entry.get("timestamp", "")[:16],
            entry.get("git_hash", ""),
        ]
        for k in param_keys:
            row.append(str(entry.get("params", {}).get(k, "")))
        vis = _visible_metrics(entry.get("metrics", {}))
        for k in all_metric_keys:
            v = vis.get(k, "")
            row.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        rows.append(row)

    sep   = "| " + " | ".join(["---"] * len(header_cols)) + " |"
    head  = "| " + " | ".join(header_cols) + " |"
    lines = ["# Experiment Log\n", head, sep]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    with open(LOG_FILE, "w") as f:
        f.write("\n".join(lines))


def _update_txt(log: list[dict]):
    """
    Write a plain-text fixed-width table — easy to copy-paste into
    a report, spreadsheet, or terminal diff.

    Columns: tag | date | solver | max_iter | C | macro_f1 | accuracy | auc | converged
    Per-class F1 intentionally excluded from this view.
    Full metrics always available in each run's metrics.json.
    """
    # Collect visible metric keys
    all_metric_keys = []
    for entry in log:
        for k in _visible_metrics(entry.get("metrics", {})):
            if k not in all_metric_keys:
                all_metric_keys.append(k)

    param_keys = list(log[0].get("params", {}).keys()) if log else []

    # Build display columns
    display_cols = ["tag", "date"] + param_keys + all_metric_keys

    # Build rows
    rows = []
    for entry in log:
        row = {
            "tag":  entry.get("tag", ""),
            "date": entry.get("timestamp", "")[:10],
        }
        for k in param_keys:
            row[k] = str(entry.get("params", {}).get(k, ""))
        vis = _visible_metrics(entry.get("metrics", {}))
        for k in all_metric_keys:
            v = vis.get(k, "")
            row[k] = f"{v:.4f}" if isinstance(v, float) else str(v)
        rows.append(row)

    # Compute column widths
    widths = {c: len(c) for c in display_cols}
    for row in rows:
        for c in display_cols:
            widths[c] = max(widths[c], len(row.get(c, "")))

    def _fmt_row(d):
        return "  ".join(str(d.get(c, "")).ljust(widths[c])
                         for c in display_cols)

    sep = "  ".join("-" * widths[c] for c in display_cols)

    lines = [
        "=" * 80,
        "EXPERIMENT LOG",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Full metrics (incl. per-class F1): see each run's metrics.json",
        "=" * 80,
        "",
        _fmt_row({c: c for c in display_cols}),
        sep,
    ]
    for row in rows:
        lines.append(_fmt_row(row))
    lines += ["", f"Total runs: {len(rows)}", ""]

    with open(TXT_LOG, "w") as f:
        f.write("\n".join(lines))
    print(f"[tracker] TXT log  → {TXT_LOG}")
