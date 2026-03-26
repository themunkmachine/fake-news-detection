"""
diagrams_split.py — Two layman-friendly diagrams explaining the temporal split.
Run:  python diagrams_split.py
Outputs: Data/diagram_timeline.png, Data/diagram_balance.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Shared style ──────────────────────────────────────────────────────────────
TRAIN_COL = "#4C72B0"
VAL_COL   = "#55A868"
TEST_COL  = "#C44E52"
REL_COL   = "#E8A838"
OTHER_COL = "#AAAAAA"

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11})


# ─────────────────────────────────────────────────────────────────────────────
# Diagram 1 — Timeline: how articles are split over time
# ─────────────────────────────────────────────────────────────────────────────

fig1, axes = plt.subplots(2, 1, figsize=(13, 7),
                          gridspec_kw={"height_ratios": [1, 2.5]})
fig1.suptitle("Diagram 1 — Splitting 995,000 Articles in Time Order",
              fontsize=14, fontweight="bold", y=1.01)

# ── Top panel: the split bar ──────────────────────────────────────────────────
ax_bar = axes[0]
ax_bar.set_xlim(0, 100)
ax_bar.set_ylim(0, 1)
ax_bar.set_yticks([])
ax_bar.set_xlabel("Articles (sorted oldest → newest)", fontsize=11)

ax_bar.barh(0.5, 80,  left=0,  height=0.6, color=TRAIN_COL, label="Train (80%)")
ax_bar.barh(0.5, 10,  left=80, height=0.6, color=VAL_COL,   label="Val   (10%)")
ax_bar.barh(0.5, 10,  left=90, height=0.6, color=TEST_COL,  label="Test  (10%)")

for x, label in [(40, "TRAIN\n796,000 articles"), (85, "VAL\n99,500"), (95, "TEST\n99,500")]:
    ax_bar.text(x, 0.5, label, ha="center", va="center",
                fontsize=9, color="white", fontweight="bold")

ax_bar.annotate("Oldest article", xy=(0, 0.05), fontsize=9, color="grey")
ax_bar.annotate("Newest article", xy=(88, 0.05), fontsize=9, color="grey")
ax_bar.axvline(80, color="white", linewidth=2, linestyle="--")
ax_bar.axvline(90, color="white", linewidth=2, linestyle="--")
ax_bar.set_title("Every article kept in the order it was published — no shuffling",
                 fontsize=10, style="italic")

# ── Bottom panel: 'reliable' grows over time ─────────────────────────────────
ax_area = axes[1]

weeks    = np.arange(1, 11)
# Approximate proportions of 'reliable' per week based on known spike
reliable_pct = [0.25, 0.28, 0.30, 0.32, 0.35, 0.40, 0.50, 0.65, 0.85, 0.88]
other_pct    = [1 - r for r in reliable_pct]

ax_area.stackplot(weeks,
                  [other_pct, reliable_pct],
                  labels=["All other classes\n(fake, bias, satire…)", "'Reliable' news"],
                  colors=[OTHER_COL, REL_COL], alpha=0.85)

ax_area.axvspan(1,   8,   alpha=0.08, color=TRAIN_COL)
ax_area.axvspan(8,   9,   alpha=0.08, color=VAL_COL)
ax_area.axvspan(9,   10,  alpha=0.08, color=TEST_COL)

ax_area.text(4.5, 0.05, "TRAIN", color=TRAIN_COL, fontweight="bold", fontsize=10, ha="center")
ax_area.text(8.5, 0.05, "VAL",   color=VAL_COL,   fontweight="bold", fontsize=10, ha="center")
ax_area.text(9.5, 0.05, "TEST",  color=TEST_COL,  fontweight="bold", fontsize=10, ha="center")

ax_area.set_xlabel("Week number", fontsize=11)
ax_area.set_ylabel("Proportion of articles", fontsize=11)
ax_area.set_title(
    "Problem: 'Reliable' articles flood the later weeks — "
    "the test set ends up heavily skewed",
    fontsize=10, style="italic"
)
ax_area.set_xticks(weeks)
ax_area.set_xticklabels([f"Wk {w}" for w in weeks])
ax_area.legend(loc="upper left", fontsize=9)
ax_area.set_ylim(0, 1)

fig1.tight_layout()
fig1.savefig("Data/diagram_timeline.png", dpi=150, bbox_inches="tight")
plt.close(fig1)
print("Saved → Data/diagram_timeline.png")


# ─────────────────────────────────────────────────────────────────────────────
# Diagram 2 — Before/After rebalancing across train / val / test
# ─────────────────────────────────────────────────────────────────────────────

classes = ["reliable", "fake", "political", "bias",
           "satire", "conspiracy", "clickbait", "other"]

# Approximate counts (illustrative, order-of-magnitude correct)
train_before = [420000, 90000, 75000, 55000, 40000, 30000, 20000, 66000]
train_after  = [ 55000, 90000, 75000, 55000, 40000, 30000, 20000, 66000]  # capped
val_mirrored = [  5500,  9000,  7500,  5500,  4000,  3000,  2000,  6600]
test_raw     = [ 84000,  5000,  3500,  2500,  1500,  1000,   800,  1200]  # untouched

x        = np.arange(len(classes))
bar_w    = 0.2
fig2, axes2 = plt.subplots(1, 3, figsize=(16, 6), sharey=False)
fig2.suptitle("Diagram 2 — What Rebalancing Does to Each Split",
              fontsize=14, fontweight="bold")

panels = [
    (axes2[0], train_before, train_after,
     "TRAIN SET\n(before → after rebalancing)",
     "'Reliable' is trimmed down so the model\n"
     "doesn't just learn to predict everything as reliable"),
    (axes2[1], val_mirrored, None,
     "VALIDATION SET\n(proportions mirrored from train)",
     "Val is adjusted to match the rebalanced\n"
     "train — used to tune the model"),
    (axes2[2], test_raw, None,
     "TEST SET\n(never touched — true future distribution)",
     "Test reflects reality: 'reliable' dominates\n"
     "because that's what actually happened"),
]

for ax, before, after, title, subtitle in panels:
    bars_b = ax.bar(x - bar_w/2 if after else x, before, bar_w if after else 0.4,
                    color=[REL_COL if c == "reliable" else OTHER_COL for c in classes],
                    alpha=0.9, label="Before" if after else None, zorder=3)
    if after:
        ax.bar(x + bar_w/2, after, bar_w,
               color=[TRAIN_COL if c == "reliable" else "#7faadd" for c in classes],
               alpha=0.9, label="After", zorder=3)
        ax.legend(fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=8)
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.set_xlabel(subtitle, fontsize=8, style="italic", color="#444444")
    ax.set_ylabel("Article count", fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    # Highlight reliable bar
    ax.axvline(x=0, color=REL_COL, linewidth=1.2, linestyle=":", alpha=0.6)

fig2.tight_layout()
fig2.savefig("Data/diagram_balance.png", dpi=150, bbox_inches="tight")
plt.close(fig2)
print("Saved → Data/diagram_balance.png")
