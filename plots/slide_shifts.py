"""Slide figure: per-token F1 and F2 movement toward the heard model token, grouped by lexical phoneme.

python plots/slide_shifts.py results/<participant>/vowels -o slides/fig_shifts_slide.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.family"] = ["Google Sans Flex", "DejaVu Sans"]
FR = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
INK, MUTED, GRID, SURFACE, MARK = "#2C3133", "#4F7262", "#D9D2C2", "#F7EEDC", "#C24A38"
MIN_N = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vowels", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args()
    w = pd.read_csv(a.vowels / "vowels.csv").dropna(subset=["move_F1_z", "move_F2_z"])
    n = w.phoneme_lexical.value_counts()
    keep = [p for p in n.index if n[p] >= MIN_N]
    rows = [(f"/{p}/", w[w.phoneme_lexical == p]) for p in keep] + [("toutes", w)]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 3.9), facecolor=SURFACE, sharey=True)
    rng = np.random.default_rng(0)
    for ax, k in zip(axes, ("F1", "F2")):
        ax.set_facecolor(SURFACE)
        ax.axvline(0, color=MUTED, lw=1)
        for i, (_, g) in enumerate(rows):
            x = g[f"move_{k}_z"].to_numpy()
            ax.scatter(x, i + rng.uniform(-0.22, 0.22, len(x)), s=18, color=MARK, alpha=0.75, lw=0, zorder=3)
            ax.plot([x.mean()] * 2, [i - 0.38, i + 0.38], color=INK, lw=2.5, zorder=4)
        ax.axhline(len(rows) - 1.5, color=GRID, lw=0.8)
        lim = np.nanmax(np.abs(w[f"move_{k}_z"])) * 1.08
        ax.set_xlim(-lim, lim)
        ax.set_title(k, loc="left", fontsize=15, color=INK, fontweight="bold")
        ax.xaxis.set_major_formatter(FR)
        ax.tick_params(colors=MUTED, labelsize=11, length=2)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("left", "right", "top"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_yticks(range(len(rows)), [f"{lab}  {len(g)}" for lab, g in rows], fontsize=13, color=INK)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    fig.supxlabel("rapprochement (z) ; > 0 = vers v2", fontsize=11.5, color=MUTED)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(a.out, facecolor=SURFACE, dpi=250)
    print(f"wrote {a.out}; phonemes {keep}")


if __name__ == "__main__":
    main()
