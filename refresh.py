#!/usr/bin/env python3
"""
refresh.py — FakeNews Dashboard Aggregator
==========================================
Scans experiment outputs and model files → builds dashboard_data.json
→ prints a coloured status table to the terminal.

In software terms this is a "dashboard aggregator" or "metrics collector" —
part of a lightweight MLOps refresh pipeline.

Usage
-----
    python refresh.py              # collect metrics + print status + write JSON
    python refresh.py --status     # print status only (no file writes)
    python refresh.py --patch      # also patch HTML marker blocks (future)

Called by Makefile:
    make status   →  python refresh.py --status
    make refresh  →  python refresh.py
    make patch    →  python refresh.py --patch
"""

import argparse
import glob
import json
import os
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent

# ── ANSI colour codes ──────────────────────────────────────────────────────────
GRN = "\033[92m"; YLW = "\033[93m"; RED = "\033[91m"; BLU = "\033[94m"
CYN = "\033[96m"; GRY = "\033[90m"; BLD = "\033[1m";  RST = "\033[0m"
DIM = "\033[2m";  MGT = "\033[95m"

# ── Model registry ─────────────────────────────────────────────────────────────
MODELS = {
    "lr":  {"label": "BoW + LR",     "pkl": "Models/lr_simple.pkl",    "vec": "Models/bow_vectorizer.pkl"},
    "svm": {"label": "TF-IDF + SVM", "pkl": "Models/svm_advanced.pkl", "vec": "Models/tfidf_vectorizer.pkl"},
    "nb":  {"label": "ComplementNB", "pkl": "Models/nb_model.pkl",     "vec": "Models/nb_vectorizer.pkl"},
    "mlp": {"label": "MLP",          "pkl": "Models/mlp_model.pkl",    "vec": "Models/mlp_vectorizer.pkl"},
}

# ── Task completion markers (files that must exist for "done") ─────────────────
TASK_MARKERS = {
    "task1":  ["Data/splits/train.parquet", "Data/splits/val.parquet", "Data/splits/test.parquet"],
    "task2":  ["Models/lr_simple.pkl",  "Models/bow_vectorizer.pkl"],
    "task2b": ["Models/nb_model.pkl",   "Models/nb_vectorizer.pkl"],
    "task3":  ["Models/svm_advanced.pkl","Models/tfidf_vectorizer.pkl"],
    "task3b": ["Models/mlp_model.pkl",  "Models/mlp_vectorizer.pkl"],
    "task4":  ["Data/results_table.png","Data/domain_gap_delta.json"],
    "task5a": ["Models/char_svm.pkl",   "Models/char_vectorizer.pkl", "Models/combined_svm.pkl"],
    "task5b": ["Models/h_stage1_clf.pkl","Models/h_stage2_clf.pkl"],
}

TASK_LABELS = {
    "task1":  "Task_1    Preprocessing + split",
    "task2":  "Task_2    BoW + Logistic Regression",
    "task2b": "Task_2b   ComplementNB (TF-IDF)",
    "task3":  "Task_3    TF-IDF + LinearSVC",
    "task3b": "Task_3b   MLP 512→256→128",
    "task4":  "Task_4    Evaluation (Test + LIAR)",
    "task5a": "Task_5a   Char N-gram experiment",
    "task5b": "Task_5b   Hierarchical classifier",
}

# ── Task status detection ──────────────────────────────────────────────────────

def check_tasks() -> dict:
    """Returns dict of task_key → 'done' | 'running' | 'partial' | 'pending'."""
    statuses = {}
    for task, required in TASK_MARKERS.items():
        present = [f for f in required if (ROOT / f).exists()]
        if len(present) == len(required):
            statuses[task] = "done"
        elif present:
            # task5a: char_vectorizer saved before char_svm → still running
            if task == "task5a" and (ROOT / "Models/char_vectorizer.pkl").exists():
                statuses[task] = "running"
            else:
                statuses[task] = "partial"
        else:
            statuses[task] = "pending"
    return statuses

# ── Experiment file helpers ────────────────────────────────────────────────────

def find_latest(pattern: str) -> str | None:
    """Return the most recently modified file matching glob pattern under Experiments/."""
    matches = sorted(
        glob.glob(str(ROOT / "Experiments" / pattern)),
        key=os.path.getmtime
    )
    return matches[-1] if matches else None

# ── Metric parsers ─────────────────────────────────────────────────────────────

def parse_task4(filepath: str | None) -> dict:
    """
    Parse Task_4 output file.
    Returns nested dict: {model_key: {fnc_macro_f1, fnc_auc, liar_macro_f1, domain_gap, ...}}
    """
    if not filepath:
        return {}
    with open(filepath) as fh:
        text = fh.read()

    metrics: dict = {}

    # ── Summary table rows ──────────────────────────────────────────────────────
    # Format: "  Name   FNC test   acc   f1-fake   f1-rel   macroF1   auc"
    row_re = re.compile(
        r'^\s{2}(.+?)\s{2,}(FNC test|LIAR)\s+'
        r'([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+|n/a)',
        re.MULTILINE,
    )
    name_map = {
        "Simple (BoW + LR)":       "lr",
        "Advanced (TF-IDF + SVM)": "svm",
        "ComplementNB (TF-IDF)":   "nb",
        "MLP Neural Net (TF-IDF)": "mlp",
        "Majority (FNC test)":     "majority",
        "Majority (LIAR)":         "majority_liar",
    }
    for m in row_re.finditer(text):
        name    = m.group(1).strip()
        dataset = m.group(2).strip()
        f1_fake = float(m.group(4))
        f1_rel  = float(m.group(5))
        macro   = float(m.group(6))
        auc_s   = m.group(7)
        auc     = float(auc_s) if auc_s != "n/a" else None
        key = name_map.get(name)
        if not key:
            continue
        metrics.setdefault(key, {})
        pfx = "fnc" if dataset == "FNC test" else "liar"
        metrics[key].update({
            f"{pfx}_f1_fake":  f1_fake,
            f"{pfx}_f1_rel":   f1_rel,
            f"{pfx}_macro_f1": macro,
            f"{pfx}_auc":      auc,
        })

    # ── Domain gaps ─────────────────────────────────────────────────────────────
    gap_re = re.compile(
        r'Domain gap \[(.+?)\]: FNC=([\d.]+)\s+LIAR=([\d.]+)\s+Δ=([-\d.]+)'
    )
    gap_name_map = {
        "Simple (BoW + LR)":       "lr",
        "Advanced (TF-IDF + SVM)": "svm",
        "ComplementNB (TF-IDF)":   "nb",
        "MLP Neural Net (TF-IDF)": "mlp",
    }
    for m in gap_re.finditer(text):
        key = gap_name_map.get(m.group(1))
        if key and key in metrics:
            metrics[key]["domain_gap"] = float(m.group(4))

    return metrics


def parse_task5a(filepath: str | None) -> dict | None:
    """
    Parse Task_5a char n-gram results from the experiment metrics.json.
    Searches the most recent task5a_chargrams experiment folder.
    Returns {A: {name, macro_f1}, B: {...}, C: {...}} or None.
    """
    # Find the most recent task5a experiment folder
    folders = sorted(
        glob.glob(str(ROOT / "Experiments" / "*task5a_chargrams*")),
        key=os.path.getmtime,
    )
    if not folders:
        return None
    metrics_path = Path(folders[-1]) / "metrics.json"
    if not metrics_path.exists():
        return None
    with open(metrics_path) as fh:
        data = json.load(fh)
    raw = data.get("metrics", {})
    # Keys are like "(A) Word TF-IDF + SVM" → macro F1 value
    label_map = {"(A)": "A", "(B)": "B", "(C)": "C"}
    results = {}
    for key, val in raw.items():
        for prefix, letter in label_map.items():
            if key.startswith(prefix):
                results[letter] = {
                    "name":     key[4:].strip(),
                    "macro_f1": float(val),
                }
    return results or None


def parse_task5b(filepath: str | None) -> dict | None:
    """Parse Task_5b hierarchical output."""
    if not filepath:
        return None
    with open(filepath) as fh:
        text = fh.read()
    result = {}
    s1 = re.search(
        r'Stage 1 — macro F1=([\d.]+)\s+F1-fake=([\d.]+)\s+F1-rel=([\d.]+)\s+AUC=([\d.]+)',
        text,
    )
    if s1:
        result["stage1"] = {
            "macro_f1": float(s1.group(1)),
            "f1_fake":  float(s1.group(2)),
            "f1_rel":   float(s1.group(3)),
            "auc":      float(s1.group(4)),
        }
    s2 = re.search(r'Stage 2 — macro F1=([\d.]+)', text)
    if s2:
        result["stage2"] = {"macro_f1": float(s2.group(1))}
    return result or None


def parse_val_from_log(tag_contains: str) -> dict | None:
    """Return metrics for the most recent matching experiment in experiment_log.json."""
    log_path = ROOT / "Experiments" / "experiment_log.json"
    if not log_path.exists():
        return None
    with open(log_path) as fh:
        log = json.load(fh)
    matches = sorted(
        [e for e in log if tag_contains in e.get("tag", "")],
        key=lambda e: e["timestamp"],
    )
    return matches[-1]["metrics"] if matches else None

# ── Dashboard data builder ─────────────────────────────────────────────────────

def build_dashboard_data() -> dict:
    """Assemble the full dashboard data dict from all sources."""
    data: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "tasks":        {},
        "models":       {},
        "extensions":   {},
        "plots":        {},
    }

    # ── Task statuses ──────────────────────────────────────────────────────────
    data["tasks"] = check_tasks()

    # ── Primary metric source: Task_4 output ──────────────────────────────────
    t4_file   = find_latest("task4_full_*.txt") or find_latest("task4_final_*.txt")
    t4_metrics = parse_task4(t4_file)

    # ── Per-model metrics ──────────────────────────────────────────────────────
    val_tag_map = {"lr": "liblinear", "svm": "tfidf_svm", "nb": "nb_adv", "mlp": "mlp_adv"}
    for mid, info in MODELS.items():
        m: dict = {"label": info["label"]}
        if mid in t4_metrics:
            m.update(t4_metrics[mid])
        val = parse_val_from_log(val_tag_map.get(mid, ""))
        if val:
            m["val_metrics"] = val
        data["models"][mid] = m

    if "majority" in t4_metrics:
        data["models"]["majority"] = {"label": "Majority baseline", **t4_metrics["majority"]}

    # ── Extensions ────────────────────────────────────────────────────────────
    data["extensions"]["char_ngrams"]  = parse_task5a(find_latest("task5a_chargrams_*.txt"))
    data["extensions"]["hierarchical"] = parse_task5b(find_latest("task5b_hierarchical_*.txt"))

    # ── Plot inventory ─────────────────────────────────────────────────────────
    plot_names = [
        "confusion_simple", "confusion_advanced", "confusion_nb", "confusion_mlp",
        "confusion_test_simple", "confusion_test_advanced", "confusion_test_nb", "confusion_test_mlp",
        "confusion_liar_simple", "confusion_liar_advanced", "confusion_liar_nb", "confusion_liar_mlp",
        "roc_simple", "roc_advanced", "roc_nb", "roc_mlp",
        "results_table", "loss_curve_mlp",
        "confusion_word_baseline", "confusion_char_only", "confusion_combined",
        "confusion_h_stage1", "confusion_h_stage2", "confusion_h_combined",
    ]
    for name in plot_names:
        data["plots"][name] = (ROOT / "Data" / f"{name}.png").exists()

    return data

# ── Terminal status printer ────────────────────────────────────────────────────

def print_status(data: dict) -> None:
    W = 62
    ts = data["generated_at"]
    tasks  = data["tasks"]
    models = data["models"]

    print(f"\n{BLD}{'═' * W}{RST}")
    print(f"{BLD}  📊  DASHBOARD STATUS  ·  {ts}{RST}")
    print(f"{BLD}{'═' * W}{RST}")

    # ── Tasks ─────────────────────────────────────────────────────────────────
    icons = {"done": f"{GRN}✓{RST}", "running": f"{YLW}▶{RST}",
             "partial": f"{YLW}◑{RST}", "pending": f"{GRY}○{RST}"}

    model_for_task = {"task2": "lr", "task2b": "nb", "task3": "svm", "task3b": "mlp"}

    print(f"\n{BLD}{BLU}  TASKS{RST}")
    for key, label in TASK_LABELS.items():
        st   = tasks.get(key, "pending")
        icon = icons[st]
        extra = ""

        mid = model_for_task.get(key)
        if mid and models.get(mid, {}).get("fnc_macro_f1"):
            m = models[mid]
            gap = m.get("domain_gap", 0)
            extra = f"  {DIM}FNC={m['fnc_macro_f1']:.4f}  Δ={gap:+.3f}{RST}"
        elif key == "task5b":
            h  = (data["extensions"].get("hierarchical") or {})
            s1 = (h.get("stage1") or {}).get("macro_f1")
            if s1:
                extra = f"  {DIM}Stage1 F1={s1:.4f}{RST}"
        elif key == "task5a":
            ch = data["extensions"].get("char_ngrams") or {}
            b  = (ch.get("B") or {}).get("macro_f1")
            if b:
                extra = f"  {DIM}Char F1={b:.4f}{RST}"

        print(f"    {icon}  {label:<38}{extra}")

    # ── Leaderboard ───────────────────────────────────────────────────────────
    print(f"\n{BLD}{BLU}  LEADERBOARD  (FNC test set, ranked by macro F1){RST}")
    hdr = f"    {'Model':<20} {'F1':>7} {'AUC':>7} {'LIAR F1':>8} {'Gap':>7}"
    print(f"{DIM}{hdr}{RST}")
    print(f"    {DIM}{'─' * 52}{RST}")

    ranked = sorted(
        [(k, v) for k, v in models.items()
         if k not in ("majority", "majority_liar") and v.get("fnc_macro_f1")],
        key=lambda x: x[1]["fnc_macro_f1"],
        reverse=True,
    )
    medals = ["🥇", "🥈", "🥉", " 4.", " 5."]
    for i, (mid, m) in enumerate(ranked):
        medal  = medals[i] if i < len(medals) else f" {i+1}."
        col    = GRN if i == 0 else (CYN if i == 1 else RST)
        f1_s   = f"{m['fnc_macro_f1']:.4f}"
        auc_s  = f"{m['fnc_auc']:.4f}"  if m.get("fnc_auc")      else "    n/a"
        liar_s = f"{m['liar_macro_f1']:.4f}" if m.get("liar_macro_f1") else "    n/a"
        gap_s  = f"{m['domain_gap']:+.3f}"   if m.get("domain_gap")    else "    n/a"
        print(f"  {medal} {col}{m['label']:<20}{RST} {f1_s}  {auc_s}  {liar_s}  {gap_s}")

    if models.get("majority", {}).get("fnc_macro_f1"):
        maj = models["majority"]
        print(f"  {GRY}     {'Majority (floor)':<20} {maj['fnc_macro_f1']:.4f}{RST}")

    # ── Extensions ───────────────────────────────────────────────────────────
    ch   = data["extensions"].get("char_ngrams")
    hier = data["extensions"].get("hierarchical")

    if ch or hier:
        print(f"\n{BLD}{BLU}  EXTENSIONS{RST}")
        if ch:
            word_f1 = (ch.get("A") or {}).get("macro_f1")
            char_f1 = (ch.get("B") or {}).get("macro_f1")
            comb_f1 = (ch.get("C") or {}).get("macro_f1")
            delta   = (char_f1 - word_f1) if char_f1 and word_f1 else None
            delta_s = f"{delta:+.4f}" if delta is not None else "pending"
            print(f"    {GRN}✓{RST}  Task_5a  Char n-grams   "
                  f"word={word_f1 or '?'}  char={char_f1 or '?'}  "
                  f"Δ={delta_s}")
        if hier:
            s1 = (hier.get("stage1") or {}).get("macro_f1")
            s2 = (hier.get("stage2") or {}).get("macro_f1")
            print(f"    {GRN}✓{RST}  Task_5b  Hierarchical   "
                  f"Stage1={s1 or '?'}  Stage2={s2 or '?'}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print(f"\n{BLD}{BLU}  PLOTS{RST}")
    plots = data["plots"]
    checks = [
        ("FNC test confusion (4 models)",
            all(plots.get(f"confusion_test_{m}") for m in ["simple","advanced","nb","mlp"])),
        ("LIAR confusion (4 models)",
            all(plots.get(f"confusion_liar_{m}") for m in ["simple","advanced","nb","mlp"])),
        ("Val confusion (4 models)",
            all(plots.get(f"confusion_{m}") for m in ["simple","advanced","nb","mlp"])),
        ("Char n-gram confusion",         bool(plots.get("confusion_char_only"))),
        ("Hierarchical combined confusion",bool(plots.get("confusion_h_combined"))),
        ("MLP loss curve",                bool(plots.get("loss_curve_mlp"))),
        ("Results table",                 bool(plots.get("results_table"))),
    ]
    for label, ok in checks:
        icon = f"{GRN}✓{RST}" if ok else f"{GRY}○{RST}"
        print(f"    {icon}  {label}")

    print(f"\n{BLD}{'═' * W}{RST}")

# ── HTML marker patching (v2 placeholder) ─────────────────────────────────────

def patch_html(data: dict) -> None:
    """
    Patch HTML files that contain <!-- RFR:key --> ... <!-- /RFR --> markers.
    Markers are added manually or by running: python refresh.py --init-markers
    Currently a stub — HTML patching via dashboard_data.js is the v2 approach.
    """
    # Write dashboard_data.js for browser consumption
    js_path = ROOT / "dashboard_data.js"
    js_content = (
        "// Auto-generated by refresh.py — do not edit manually\n"
        f"// Generated: {data['generated_at']}\n"
        "window.DASHBOARD = "
        + json.dumps(data, indent=2)
        + ";\n"
    )
    js_path.write_text(js_content)
    size = js_path.stat().st_size / 1024
    print(f"  {GRN}✓{RST}  dashboard_data.js  written → {size:.1f} KB  (browser-ready)")

# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FakeNews dashboard aggregator — collects metrics, writes JSON, prints status"
    )
    parser.add_argument("--status", action="store_true",
                        help="Print status only — no file writes")
    parser.add_argument("--patch",  action="store_true",
                        help="Also write dashboard_data.js for browser consumption")
    args = parser.parse_args()

    data = build_dashboard_data()
    print_status(data)

    if not args.status:
        out = ROOT / "dashboard_data.json"
        out.write_text(json.dumps(data, indent=2))
        size = out.stat().st_size / 1024
        print(f"\n  {GRN}✓{RST}  dashboard_data.json  written → {size:.1f} KB\n")

    if args.patch:
        patch_html(data)


if __name__ == "__main__":
    main()
