"""Converts Colab M6-M9 outputs into measure.py-format CSVs and stages processed wavs for local M1/M4.

usage: nn_collect.py COLAB_OUT RESULTS
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

O, R = Path(sys.argv[1]), Path(sys.argv[2])
B = Path(sys.argv[3]) if len(sys.argv) > 3 else None
SPLIT = {  # bundle dir -> (results subdir, file prefix)
    "syn_original": ("synth/original", "original"),
    "syn_denoised": ("synth/denoised", "denoised"),
    "model": ("original", "model"),
    "model_alt": ("original", "model_alt"),
    "model_denoised": ("denoised", "model_denoised"),
    "model_alt_denoised": ("denoised", "model_alt_denoised"),
}


def write(df, method):
    d = df.file.str.split("/").str[0]
    df = df.assign(
        sub=d.map(lambda k: SPLIT[k][0]), file=d.map(lambda k: SPLIT[k][1]) + "/" + df.file.str.split("/").str[1]
    )
    for sub, g in df.groupby("sub"):
        p = R / sub / f"{method}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        g.drop(columns="sub").to_csv(p, index=False)
        print(p, len(g))


def m7(toks):
    rows = []
    for (d, stem), g in toks.groupby(["dir", "stem"]):
        p = O / "m7" / d / f"{stem}.pred"
        if not p.exists():
            continue
        tr = np.loadtxt(p, ndmin=2)
        for r in g.itertuples():
            lo, hi = r.t0 + 0.25 * (r.t1 - r.t0), r.t0 + 0.75 * (r.t1 - r.t0)
            a = tr[(tr[:, 0] >= lo - 0.005) & (tr[:, 0] <= hi + 0.005), 1:4]
            med = np.median(a, axis=0) if len(a) else np.full(3, np.nan)
            jit = np.median(np.abs(np.diff(a[:, 1]))) if len(a) > 1 else np.nan
            rows.append(
                {
                    "file": f"{d}/{stem}",
                    "word": r.word,
                    "phone": r.phone,
                    "t0": r.t0,
                    "t1": r.t1,
                    "config": "heatmap",
                    "F1": med[0],
                    "F2": med[1],
                    "F3": med[2],
                    "jit2": jit,
                    "nfr": len(a),
                }
            )
    return pd.DataFrame(rows)


def stage(variant, wavs):
    """Copies processed wavs to RESULTS/proc/<variant>/<dir>/<stem>.wav, stripping tool suffixes."""
    for w in wavs:
        stem = w.stem.split("_DeepFilterNet")[0].removesuffix("_enhanced")
        dst = R / "proc" / variant / w.parent.name / f"{stem}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(w, dst)


toks = pd.read_csv(O.parent / "bundle/tokens.csv" if B is None else B / "tokens.csv")
if m6 := sorted((O / "m6").glob("M6_*.csv")):
    write(pd.concat(map(pd.read_csv, m6)), "M6")
if (O / "m7").exists():
    write(m7(toks), "M7")
for v, pat in (("dfn", "m8_dfn/*/*.wav"), ("demucs", "m8_demucs/*/*_enhanced.wav"), ("audiosr", "m9_audiosr/*/*.wav")):
    ws = sorted(O.glob(pat))
    stage(v, ws)
    print(v, len(ws), "wavs")
