"""
diagram_results.py — Visual summary of the actual datasplit.py output.
Run:  python diagram_results.py
Output: Data/diagram_split_results.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})

CLASSES = [
    "political", "bias", "fake", "conspiracy", "rumor",
    "reliable", "unknown", "unreliable", "clickbait", "satire", "junksci", "hate"
]

# ── Actual numbers from datasplit.py output ───────────────────────────────────
TRAIN_PRE  = [172246, 124767, 98554, 95912, 50308, 92224, 39032, 16938, 26306, 11650, 13454, 8502]
TRAIN_POST = [172246, 124767, 98554, 95912, 50308, 39032, 39032, 16938, 26306, 11650, 13454, 8502]
VAL        = [  1662,   1204,   951,   925,   485,   376,   376,   163,   253,   112,   129,   82]
TEST       = [  8605,   2288,   748,   476,  3070, 62947,  2774, 16969,   677,   149,   411,   15]

COLORS = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2",
    "#E8A838", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD", "#c44e52"
]
REL_IDX = CLASSES.index("reliable")

fig = plt.figure(figsize=(16, 12))
fig.suptitle("Temporal Stratified Split — Actual Results", fontsize=15, fontweight="bold", y=1.01)

gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35)

# ─────────────────────────────────────────────────────────────────────────────
# Panel A — Train: before vs after rebalancing
# ─────────────────────────────────────────────────────────────────────────────
ax_a = fig.add_subplot(gs[0, 0])
x = np.arange(len(CLASSES))
w = 0.38

bars_pre  = ax_a.bar(x - w/2, TRAIN_PRE,  w, label="Before (796,000)", color=COLORS, alpha=0.45)
bars_post = ax_a.bar(x + w/2, TRAIN_POST, w, label="After  (742,808)", color=COLORS, alpha=0.95)

# Arrow showing reliable drop
ax_a.annotate(
    f"92,224 → 39,032\n(capped to median)",
    xy=(REL_IDX + w/2, 39032), xytext=(REL_IDX + 2.2, 110000),
    arrowprops=dict(arrowstyle="->", color="#E8A838", lw=1.5),
    fontsize=8, color="#E8A838", fontweight="bold"
)

ax_a.set_xticks(x)
ax_a.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=8)
ax_a.set_title("A — Train Set: Before vs After Rebalancing", fontweight="bold")
ax_a.set_ylabel("Article count")
ax_a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
ax_a.legend(fontsize=8)
ax_a.grid(axis="y", linestyle="--", alpha=0.3)
ax_a.spines[["top", "right"]].set_visible(False)

# ─────────────────────────────────────────────────────────────────────────────
# Panel B — Test set distribution (untouched)
# ─────────────────────────────────────────────────────────────────────────────
ax_b = fig.add_subplot(gs[0, 1])
bar_colors_test = ["#E8A838" if c == "reliable" else "#AAAAAA" for c in CLASSES]
ax_b.bar(x, TEST, color=bar_colors_test, alpha=0.9)
ax_b.set_xticks(x)
ax_b.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=8)
ax_b.set_title("B — Test Set: Untouched (99,500 rows)", fontweight="bold")
ax_b.set_ylabel("Article count")
ax_b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
ax_b.grid(axis="y", linestyle="--", alpha=0.3)
ax_b.spines[["top", "right"]].set_visible(False)
ax_b.text(REL_IDX, 63000, "63.3%\nof test", ha="center", fontsize=8,
          fontweight="bold", color="#E8A838")

rel_patch  = mpatches.Patch(color="#E8A838", label="'reliable' (dominates future)")
oth_patch  = mpatches.Patch(color="#AAAAAA", label="All other classes")
ax_b.legend(handles=[rel_patch, oth_patch], fontsize=8)

# ─────────────────────────────────────────────────────────────────────────────
# Panel C — All three splits side by side as % (proportions)
# ─────────────────────────────────────────────────────────────────────────────
ax_c = fig.add_subplot(gs[1, 0])

def to_pct(counts):
    t = sum(counts)
    return [c / t * 100 for c in counts]

pct_train = to_pct(TRAIN_POST)
pct_val   = to_pct(VAL)
pct_test  = to_pct(TEST)

x3    = np.arange(len(CLASSES))
w3    = 0.26
ax_c.bar(x3 - w3,   pct_train, w3, color=COLORS, alpha=0.9,  label="Train (rebalanced)")
ax_c.bar(x3,        pct_val,   w3, color=COLORS, alpha=0.55, label="Val   (mirrored)")
ax_c.bar(x3 + w3,   pct_test,  w3, color=COLORS, alpha=0.30, label="Test  (true dist.)")

ax_c.set_xticks(x3)
ax_c.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=8)
ax_c.set_title("C — Class Proportions Across All Three Splits", fontweight="bold")
ax_c.set_ylabel("% of split")
ax_c.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax_c.legend(fontsize=8)
ax_c.grid(axis="y", linestyle="--", alpha=0.3)
ax_c.spines[["top", "right"]].set_visible(False)

# ─────────────────────────────────────────────────────────────────────────────
# Panel D — Split sizes summary (stacked bar)
# ─────────────────────────────────────────────────────────────────────────────
ax_d = fig.add_subplot(gs[1, 1])

splits     = ["Train\n(rebalanced)", "Val\n(mirrored)", "Test\n(untouched)"]
totals     = [742808, 6718, 99500]
rel_counts = [39032,   376, 62947]
oth_counts = [t - r for t, r in zip(totals, rel_counts)]

xd = np.arange(3)
ax_d.bar(xd, oth_counts, color="#4C72B0", label="Other classes", alpha=0.9)
ax_d.bar(xd, rel_counts, bottom=oth_counts, color="#E8A838", label="'reliable'", alpha=0.9)

for i, (tot, rel, oth) in enumerate(zip(totals, rel_counts, oth_counts)):
    ax_d.text(i, tot + 5000, f"{tot:,}", ha="center", fontsize=9, fontweight="bold")
    pct = rel / tot * 100
    ax_d.text(i, oth + rel/2, f"{pct:.0f}%", ha="center", fontsize=8,
              color="white", fontweight="bold")

ax_d.set_xticks(xd)
ax_d.set_xticklabels(splits, fontsize=10)
ax_d.set_title("D — Split Sizes & 'Reliable' Share", fontweight="bold")
ax_d.set_ylabel("Article count")
ax_d.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
ax_d.legend(fontsize=9)
ax_d.grid(axis="y", linestyle="--", alpha=0.3)
ax_d.spines[["top", "right"]].set_visible(False)

plt.savefig("Data/diagram_split_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → Data/diagram_split_results.png")
