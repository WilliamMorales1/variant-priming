"""Plot one participant's mean F1/F2 per lexical phoneme against the heard model token, before and after.

python plots/vowel_chart.py results/<participant>/vowels [--tokens] [--min-n 3] [-o out.png]

Reads vowels.csv from analyse_vowels.py (z units: participant Lobanov from before tokens, model talker its own).
Each phoneme_lexical group mean is drawn as its symbol: heard model token black, before light, after blue,
with an arrow from before to after. Axes follow phonetic convention: F2 decreasing left to right on top,
F1 increasing downward on the right.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import patheffects
from matplotlib.lines import Line2D

AFTER, BEFORE = "#2a78d6", "#86b6ef"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d3", "#fcfcfb"
SYMBOL_FONT = "DejaVu Serif"


def heard_cols(w):
    """heard_cols adds zF1_heard / zF2_heard from the model version each token's participant heard."""
    for k in ("F1", "F2"):
        w[f"z{k}_heard"] = [r[f"z{k}_{h}"] for h, (_, r) in zip(w.heard, w.iterrows())]
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vowels", type=Path)
    ap.add_argument("--tokens", action="store_true", help="also draw each after token")
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("-o", "--out", type=Path)
    a = ap.parse_args()
    w = pd.read_csv(a.vowels / "vowels.csv").dropna(subset=["zF1_before", "zF1_after", "zF2_before", "zF2_after"])
    w = heard_cols(w)
    g = w.groupby("phoneme_lexical")[["zF1_before", "zF2_before", "zF1_after", "zF2_after",
                                       "zF1_heard", "zF2_heard"]].mean()
    n = w.phoneme_lexical.value_counts()
    g = g[n.reindex(g.index) >= a.min_n]

    fig, ax = plt.subplots(figsize=(7, 5.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    halo = [patheffects.withStroke(linewidth=3, foreground=SURFACE)]
    if a.tokens:
        t = w[w.phoneme_lexical.isin(g.index)]
        ax.scatter(t.zF2_after, t.zF1_after, s=10, color=AFTER, alpha=0.35, lw=0, zorder=2)
    for ph, r in g.iterrows():
        ax.annotate("", xy=(r.zF2_after, r.zF1_after), xytext=(r.zF2_before, r.zF1_before), zorder=3,
                    arrowprops={"arrowstyle": "-|>", "color": AFTER, "lw": 1.5, "mutation_scale": 10, "shrinkA": 8, "shrinkB": 8})
        for x, y, c, s in ((r.zF2_heard, r.zF1_heard, INK, 20), (r.zF2_before, r.zF1_before, BEFORE, 15),
                           (r.zF2_after, r.zF1_after, AFTER, 15)):
            ax.text(x, y, ph, color=c, fontsize=s, ha="center", va="center", fontfamily=SYMBOL_FONT,
                    path_effects=halo, zorder=4)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_xlabel("F2 (z)", color=MUTED)
    ax.set_ylabel("F1 (z)", color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=2)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.margins(0.08)
    ax.legend(handles=[Line2D([], [], ls="", marker="$a$", ms=10, color=c, label=lab) for c, lab in
                       ((INK, "model, heard version"), (BEFORE, "participant before"),
                        (AFTER, "participant after"))],
              loc="lower left", frameon=False, fontsize=9, labelcolor=MUTED)
    ax.set_title(f"mean per lexical phoneme, n >= {a.min_n} ({len(g)} phonemes, {len(w)} tokens)",
                 loc="left", fontsize=10, color=MUTED, pad=24)
    fig.tight_layout()
    out = a.out or a.vowels / "vowel_chart.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
