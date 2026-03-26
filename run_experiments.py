"""
run_experiments.py — Run all Task 2 presets unattended.

Skips any preset whose tag already exists in Experiments/experiment_log.json.
Results are saved to Experiments/<timestamp>_<tag>/ and summarised in
Experiments/experiment_log.md.

Usage
-----
  python run_experiments.py

To force a re-run of a specific tag, delete its entry from
Experiments/experiment_log.json first.
"""

import time
import pandas as pd
from Task_2 import load_splits, binarise, run_preset
from experiment_tracker import already_logged

# Rough time estimates per solver (seconds) — used for ETA only
_SOLVER_EST = {"saga": 300, "lbfgs": 120, "liblinear": 40}


def _fmt(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)}s"
    return f"{int(seconds)//60}m {int(seconds)%60:02d}s"


def _progress_header(done: int, total: int, elapsed: float,
                     remaining_presets: list[dict], completed: list[dict]):
    bar_len = 30
    filled  = int(bar_len * done / total) if total else 0
    bar     = "█" * filled + "░" * (bar_len - filled)

    avg_per_run = elapsed / done if done else 0
    # ETA: use actuals where available, estimates for remaining
    eta = 0.0
    for cfg in remaining_presets:
        if avg_per_run > 0:
            eta += avg_per_run
        else:
            eta += _SOLVER_EST.get(cfg["solver"], 120)

    print(f"\n  ┌─ Progress ─────────────────────────────────────────────┐")
    print(f"  │  [{bar}] {done}/{total}               │")
    print(f"  │  Elapsed : {_fmt(elapsed):<10}  ETA : {_fmt(eta):<10}           │")
    if completed:
        last = completed[-1]
        print(f"  │  Last ✓  : {last['tag']:<20} ({_fmt(last['elapsed_s'])})       │")
    print(f"  └────────────────────────────────────────────────────────┘")

# ── Presets ───────────────────────────────────────────────────────────────────
# Already run (will be auto-skipped):
#   saga / max_iter=1000  — did not converge
#   saga / max_iter=2000  — did not converge (tag: saga_2k)

PRESETS = [
    # ── saga (extend iterations) ──────────────────────────────────────────────
    {"tag": "saga_5k",          "solver": "saga",       "max_iter": 5000, "C": 1.0, "vocab_size": 10_000},

    # ── lbfgs ─────────────────────────────────────────────────────────────────
    {"tag": "lbfgs_1k",         "solver": "lbfgs",      "max_iter": 1000, "C": 1.0, "vocab_size": 10_000},
    {"tag": "lbfgs_3k",         "solver": "lbfgs",      "max_iter": 3000, "C": 1.0, "vocab_size": 10_000},

    # ── liblinear (fastest on large sparse binary) ────────────────────────────
    {"tag": "liblinear_1k",     "solver": "liblinear",  "max_iter": 1000, "C": 1.0, "vocab_size": 10_000},
    {"tag": "liblinear_3k",     "solver": "liblinear",  "max_iter": 3000, "C": 1.0, "vocab_size": 10_000},

    # ── liblinear with lighter regularisation ─────────────────────────────────
    {"tag": "liblinear_1k_c05", "solver": "liblinear",  "max_iter": 1000, "C": 0.5, "vocab_size": 10_000},
]


def print_summary(results: list[dict]):
    print(f"\n{'═'*70}")
    print("  EXPERIMENT SUMMARY")
    print(f"{'═'*70}")
    print(f"  {'Tag':<22} {'Solver':<12} {'iter':>5} {'C':>5} "
          f"{'F1-fake':>8} {'F1-rel':>7} {'AUC':>7} {'Conv?':>6}")
    print(f"  {'─'*70}")
    for r in results:
        print(
            f"  {r['tag']:<22} {r['solver']:<12} {r['max_iter']:>5} "
            f"{r['C']:>5.1f} {r['f1_fake']:>8.4f} {r['f1_reliable']:>7.4f} "
            f"{str(r.get('roc_auc','N/A')):>7} "
            f"{'YES' if r.get('converged') else 'NO':>6}"
        )
    print()


if __name__ == "__main__":
    session_start = time.perf_counter()

    print("[run_experiments] Loading and binarising data once ...")
    train_raw, val_raw = load_splits()
    train = binarise(train_raw)
    val   = binarise(val_raw)
    del train_raw, val_raw

    # Separate presets into to-run and already-done
    to_run  = [c for c in PRESETS if not already_logged(c["tag"])]
    skipped = [c["tag"] for c in PRESETS if already_logged(c["tag"])]
    total   = len(to_run)

    if skipped:
        print(f"\n  Skipping {len(skipped)} already-logged: {skipped}")

    if not to_run:
        print("\n[run_experiments] All presets already logged — nothing to run.")
    else:
        print(f"\n  {total} preset(s) queued:")
        for i, cfg in enumerate(to_run, 1):
            est = _SOLVER_EST.get(cfg["solver"], 120)
            print(f"    {i}. {cfg['tag']:<22} solver={cfg['solver']:<10} "
                  f"max_iter={cfg['max_iter']:>5}  est. ~{_fmt(est)}")

    results   = []
    done      = 0
    elapsed_total = 0.0

    for cfg in to_run:
        tag            = cfg["tag"]
        remaining_cfgs = to_run[done + 1:]

        # ── Pre-run banner ────────────────────────────────────────────────────
        _progress_header(done, total, elapsed_total, remaining_cfgs, results)
        print(f"\n  ▶  Starting [{done+1}/{total}] : {tag}")
        print(f"     solver={cfg['solver']}  max_iter={cfg['max_iter']}  C={cfg['C']}")

        t0 = time.perf_counter()
        m  = run_preset(cfg, train=train, val=val)
        elapsed = time.perf_counter() - t0

        done          += 1
        elapsed_total += elapsed
        result_row     = {**cfg, **m, "elapsed_s": round(elapsed, 1)}
        results.append(result_row)

        # ── Post-run banner ───────────────────────────────────────────────────
        print(f"\n  ✓  [{tag}] finished in {_fmt(elapsed)}"
              f"  |  F1-fake={m['f1_fake']:.4f}  F1-rel={m['f1_reliable']:.4f}"
              f"  |  converged={'YES' if m.get('converged') else 'NO'}")

    # ── Final summary ─────────────────────────────────────────────────────────
    _progress_header(done, total, elapsed_total, [], results)

    if results:
        print_summary(results)

    total_time = time.perf_counter() - session_start
    print(f"  Total wall time: {_fmt(total_time)}")
    print(f"\n[run_experiments] Full log → Experiments/experiment_log.md")
