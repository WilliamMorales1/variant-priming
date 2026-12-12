"""Scores formant methods: synthetic error against the full-band reference, real-data F2 ordering per phoneme."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results/f2_methods")
ORDER = ["i", "e", "ɛ", "a", "ɔ", "o", "u"]
PASS_ERR = 150  # Hz; below the 150-250 Hz F2 gap between neighbouring French front vowels
METHODS = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]
AUDIO = ["denoised", "original", "dfn", "demucs", "audiosr"]  # dfn/demucs/audiosr = M8/M9 preprocessing of original


def key(df):
    return df.assign(stem=df.file.str.split("/").str[-1], t0=df.t0.round(3))


def ordering(df, by=None):
    """Failed checks among adjacent present phonemes of ORDER plus y < i, per talker; 0 = all hold."""
    out = {}
    for d, g in df.groupby(by if by is not None else df.file.str.split("/").str[0]):
        m = g.groupby("phone").F2.median().dropna()
        chain = [v for v in ORDER if v in m]
        bad = [f"{a}<{b}" for a, b in itertools.pairwise(chain) if not m[a] > m[b]]
        if "y" in m and "i" in m and not m["y"] < m["i"]:
            bad.append("y>i")
        out[d] = bad
    return out


def main():
    ref = key(pd.read_csv(R / "synth/ref/REF.csv"))
    ft, burg = ref[ref.config == "ft"], ref[ref.config == "burg"]
    agree = ft.merge(burg, on=["stem", "t0"], suffixes=("", "_b"))
    lines = ["# Phase 1: F2 recovery on band-limited model audio", ""]
    lines += [
        (
            f"Reference: FastTrack-style selection on full-band 22 kHz piper audio ({len(ft)} vowel tokens, 36 files, "
            "3 voices). Agreement with fixed Burg (5 formants, 5500/5000 Hz): median |dF2| "
            f"{(agree.F2 - agree.F2_b).abs().median():.0f} Hz, |dF1| {(agree.F1 - agree.F1_b).abs().median():.0f} Hz."
        ),
        "Reference F2 order failures per voice: "
        + "; ".join(f"{k}: {' '.join(v) or 'none'}" for k, v in ordering(ft, ft.stem.str.split("_").str[0]).items())
        + ".",
        "",
    ]
    grid = []
    for audio in AUDIO:
        for m in METHODS:
            if not (R / f"synth/{audio}/{m}.csv").exists() or not (R / f"{audio}/{m}.csv").exists():
                continue
            syn = key(pd.read_csv(R / f"synth/{audio}/{m}.csv")).merge(
                ft[["stem", "t0", "F1", "F2"]], on=["stem", "t0"], suffixes=("", "_ref")
            )
            real = pd.read_csv(R / f"{audio}/{m}.csv")
            for cfg, g in syn.groupby("config"):
                e1, e2 = (g.F1 - g.F1_ref).abs(), (g.F2 - g.F2_ref).abs()
                rg = real[real.config == cfg]
                order = ordering(rg)
                per_v = g.assign(e2=e2).groupby("phone").e2.median()
                grid.append(
                    {
                        "audio": audio,
                        "method": m,
                        "config": cfg,
                        "syn_F1_err": e1.median(),
                        "syn_F2_err": e2.median(),
                        "syn_F2_gross": (e2.fillna(1e9) > 300).mean(),
                        "syn_F2_worst_vowel": f"{per_v.idxmax()} {per_v.max():.0f}" if per_v.notna().any() else "-",
                        "syn_missing": e2.isna().mean(),
                        "real_order": " / ".join(" ".join(v) or "ok" for v in order.values()),
                        "real_order_fail": sum(len(v) for v in order.values()),
                        "real_F2_sd": rg.groupby("phone").F2.std().median(),
                        "real_jit2": rg.jit2.median(),
                        "real_missing": rg.F2.isna().mean(),
                        **{f"err_{v}": per_v.get(v, np.nan) for v in ORDER + ["y", "ø", "œ", "ə"]},
                    }
                )
    g = pd.DataFrame(grid)
    g["pass"] = (g.syn_F2_err <= PASS_ERR) & (g.real_order_fail == 0) & (g.syn_missing < 0.05) & (g.real_missing < 0.05)
    g.to_csv(R / "grid.csv", index=False)
    best = g.sort_values("syn_F2_err").groupby(["audio", "method"]).head(1).sort_values(["audio", "syn_F2_err"])
    cols = [
        "audio",
        "method",
        "config",
        "syn_F1_err",
        "syn_F2_err",
        "syn_F2_gross",
        "syn_missing",
        "syn_F2_worst_vowel",
        "real_order",
        "real_F2_sd",
        "real_jit2",
        "real_missing",
        "pass",
    ]
    win = g[g["pass"]].sort_values("syn_F2_err").head(1)
    lines += [
        "Decision (lowest synthetic F2 error among passing configs, any audio): "
        + (
            " ".join(win[["audio", "method", "config"]].iloc[0]) + f", {win.syn_F2_err.iloc[0]:.0f} Hz"
            if len(win)
            else "none"
        )
        + ".",
        "",
        "M4 is the FastTrack selection rule reimplemented in Python, not the Praat plugin.",
        "",
        "Colab methods (T4, `f2/colab/run_nn.sh`, collected by `f2/nn_collect.py`):",
        "",
        (
            "- M6 DeepFormants (MLSpeech pretrained; rnn/crnn tracks, ff/cnn window estimates) on denoised and original audio. "
            "Fails: real F2 order broken on both talkers (i<e, e<ɛ, y>i); /i/ F2 underestimated by ~540 Hz. Trained on full-band speech."
        ),
        "- M7 FormantsTracker heat-map (MLSpeech pretrained). Fails: real F2 order (model_alt i<e on original; model_alt o<u on denoised).",
        (
            "- M8 neural denoise of original audio, then local M1/M4: dfn = DeepFilterNet3, demucs = denoiser dns64. "
            "Outputs same length, lag 0 ms, so original TextGrids reused. dfn fails real order (i<e on model); demucs passes."
        ),
        (
            "- M9 bandwidth extension: audiosr = AudioSR 0.0.7 `speech` model (seed 42, 50 DDIM steps, guidance 3.5) to 48 kHz, then local M1/M4. "
            "Lag 0 ms; 4-6 kHz energy raised from about -89 dB to -25..-31 dB re 300-1000 Hz. Accepted: synthetic F2 error drops below original. "
            "Generative, so output depends on seed and GPU run; seed robustness not tested. NU-Wave 2 not tried: no packaged pretrained weights."
        ),
        "",
    ]
    lines += [
        (
            f"Pass = synthetic median |F2 err| <= {PASS_ERR} Hz and all F2 order checks hold on both real talkers "
            "(i>e>ɛ>a>ɔ>o>u, y<i), under 5% missing tokens. syn_F2_gross = share of tokens off by >300 Hz or missing. real_order = failed checks per talker (model / model_alt); phonemes absent for a talker are skipped."
        ),
        "",
        "## Best config per method (lowest synthetic F2 error)",
        "",
        best[cols].round(3).to_markdown(index=False),
        "",
        "## Per-vowel synthetic F2 error, best configs (Hz)",
        "",
        best[["audio", "method", "config"] + [c for c in g.columns if c.startswith("err_")]]
        .round(0)
        .to_markdown(index=False),
        "",
        f"## Passing configs: {int(g['pass'].sum())} of {len(g)}",
        "",
        g[g["pass"]].sort_values("syn_F2_err")[cols].head(15).round(3).to_markdown(index=False)
        if g["pass"].any()
        else "none",
        "",
    ]
    (R / "SUMMARY.md").write_text("\n".join(lines))
    print("\n".join(lines))


main()
