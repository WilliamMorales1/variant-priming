"""Plot each vowel token's before -> after change relative to the heard model token, one panel per lexical phoneme.

python plots/movement_chart.py results/<participant>/vowels [--min-n 3] [-o out.png]

Reads vowels.csv from analyse_vowels.py. Origin = heard model token (z). An arrow runs from the participant's
before token to the after token, both minus the heard token, so arrows that end nearer the origin moved toward it
(move_2d_z > 0, drawn dark). Axes reversed as in a vowel chart: F2 decreasing left to right, F1 increasing down.
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

TOWARD, AWAY = "#2a78d6", "#b5b4ae"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d8d3", "#fcfcfb"
SYMBOL_FONT = "DejaVu Serif"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vowels", type=Path)
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("-o", "--out", type=Path)
    a = ap.parse_args()
    w = pd.read_csv(a.vowels / "vowels.csv").dropna(subset=["move_2d_z"])
    for k in ("F1", "F2"):
        heard = np.array([r[f"z{k}_{h}"] for h, (_, r) in zip(w.heard, w.iterrows())])
        w[f"d{k}_before"], w[f"d{k}_after"] = w[f"z{k}_before"] - heard, w[f"z{k}_after"] - heard
    n = w.phoneme_lexical.value_counts()
    phonemes = [p for p in n.index if n[p] >= a.min_n]
    cols = 4
    rows = math.ceil(len(phonemes) / cols)
    lim = np.nanmax(np.abs(w[["dF1_before", "dF1_after", "dF2_before", "dF2_after"]].to_numpy())) * 1.05
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.3 * rows), facecolor=SURFACE,
                             sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat[len(phonemes):]:
        ax.set_visible(False)
    for ax, ph in zip(axes.flat, phonemes):
        g = w[w.phoneme_lexical == ph]
        ax.set_facecolor(SURFACE)
        ax.axhline(0, color=GRID, lw=0.6)
        ax.axvline(0, color=GRID, lw=0.6)
        for r in g.itertuples():
            c = TOWARD if r.move_2d_z > 0 else AWAY
            ax.annotate("", xy=(r.dF2_after, r.dF1_after), xytext=(r.dF2_before, r.dF1_before), zorder=3,
                        arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.0, "mutation_scale": 7, "shrinkA": 0, "shrinkB": 0})
        ax.scatter([0], [0], s=36, color=INK, zorder=4)
        ax.set_xlim(lim, -lim)
        ax.set_ylim(lim, -lim)
        ax.set_aspect("equal")
        toward = int((g.move_2d_z > 0).sum())
        ax.set_title(f"/{ph}/  {toward}/{len(g)}", loc="left", fontsize=11, color=INK, fontfamily=SYMBOL_FONT)
        ax.tick_params(colors=MUTED, labelsize=8, length=2)
        for s in ax.spines.values():
            s.set_color(GRID)
    fig.supxlabel("F2 − heard model token (z)", fontsize=10, color=MUTED)
    fig.supylabel("F1 − heard model token (z)", fontsize=10, color=MUTED)
    fig.legend(handles=[Line2D([], [], color=TOWARD, label="moved toward heard token"),
                        Line2D([], [], color=AWAY, label="moved away"),
                        Line2D([], [], ls="", marker="o", color=INK, label="heard model token")],
               loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = a.out or a.vowels / "movement_chart.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}; {len(phonemes)} phonemes, {len(w)} tokens")


if __name__ == "__main__":
    main()
