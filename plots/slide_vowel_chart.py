"""Slide vowel chart: participant mean F1/F2 per lexical phoneme, arrow from before to after reading.

python plots/slide_vowel_chart.py results/<participant>/vowels -o slides/fig_vowel_chart.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = ["Google Sans Flex", "DejaVu Sans"]
INK, MUTED, GRID, SURFACE, TOWARD, AWAY = "#2C3133", "#4F7262", "#D9D2C2", "#F7EEDC", "#C24A38", "#8C9A93"
MIN_N = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vowels", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args()
    w = pd.read_csv(a.vowels / "vowels.csv").dropna(subset=["F1_before", "F1_after", "F2_before", "F2_after"])
    g = w.groupby("phoneme_lexical").agg(n=("F1_before", "size"), F1b=("F1_before", "mean"),
                                         F1a=("F1_after", "mean"), F2b=("F2_before", "mean"),
                                         F2a=("F2_after", "mean"), move=("move_2d_hz", "mean"))
    g = g[g.n >= MIN_N]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for ph, r in g.iterrows():
        c = TOWARD if r.move > 0 else AWAY
        ax.scatter(r.F2b, r.F1b, s=30, facecolor=SURFACE, edgecolor=c, lw=1.4, zorder=3)
        ax.annotate("", xy=(r.F2a, r.F1a), xytext=(r.F2b, r.F1b), zorder=4,
                    arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.8, "mutation_scale": 11, "shrinkA": 3, "shrinkB": 0})
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_xlabel("F2 (Hz)", fontsize=11, color=MUTED)
    ax.set_ylabel("F1 (Hz)", fontsize=11, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=10, length=2)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.margins(0.1)
    fig.canvas.draw()
    # Label sits opposite the arrow so symbol never covers its own movement.
    for ph, r in g.iterrows():
        b, e = ax.transData.transform([(r.F2b, r.F1b), (r.F2a, r.F1a)])
        d = b - e
        d = d / (np.hypot(*d) or 1) if np.hypot(*d) > 1 else np.array([0.0, 1.0])
        ax.annotate(ph, (r.F2b, r.F1b), xytext=tuple(d * 13), textcoords="offset points", fontsize=15,
                    color=INK, ha="center", va="center", zorder=5, fontfamily="Noto Sans")
    leg = [Line2D([], [], color=TOWARD, lw=2, label="vers le modèle"),
           Line2D([], [], color=AWAY, lw=2, label="s'éloigne du modèle"),
           Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=MUTED, label="avant"),
           Line2D([], [], marker=">", ls="", color=MUTED, label="après")]
    ax.legend(handles=leg, loc="lower left", fontsize=10, frameon=False, labelcolor=INK, ncol=1)
    fig.tight_layout()
    fig.savefig(a.out, facecolor=SURFACE, dpi=250)
    print(f"wrote {a.out}; {len(g)} phonemes; toward: {list(g[g.move > 0].index)}")


if __name__ == "__main__":
    main()
