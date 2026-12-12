"""M6 DeepFormants: per-token F1-F3 from rnn/crnn tracks (central half median) and ff/cnn window estimates.

usage (cwd = DeepFormants checkout): deepformants.py BUNDLE OUT [DIR ...]
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

sys.path.insert(0, ".")
import formants

B, O = Path(sys.argv[1]), Path(sys.argv[2])
O.mkdir(parents=True, exist_ok=True)
toks = pd.read_csv(B / "tokens.csv")
if len(sys.argv) > 3:
    toks = toks[toks.dir.isin(sys.argv[3:])]
tmp = Path(tempfile.mkdtemp())
rows = []
for (d, stem), g in toks.groupby(["dir", "stem"]):
    sr, x = wavfile.read(B / "wav" / d / f"{stem}.wav")
    x = x.astype(np.float64) * (1 if x.dtype == np.int16 else 32767)
    # LPC (levinson) raises on all-zero frames; +-1 LSB dither; reader accepts PCM only
    x = np.clip(np.round(x + np.random.default_rng(0).normal(0, 1, len(x))), -32768, 32767).astype(np.int16)
    wav = str(tmp / f"{d}_{stem}.wav")
    wavfile.write(wav, sr, x)
    for be in ("rnn", "crnn"):
        out = O / "tracks" / d / f"{stem}_{be}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            formants.track(wav, str(out), be)
            tr = pd.read_csv(out)
        except Exception as ex:  # noqa: BLE001
            print("track fail", d, stem, be, ex)
            tr = pd.DataFrame(columns=["F1", "F2", "F3"])
        t = np.arange(len(tr)) * 0.01
        for r in g.itertuples():
            lo, hi = r.t0 + 0.25 * (r.t1 - r.t0), r.t0 + 0.75 * (r.t1 - r.t0)
            a = tr[(t >= lo - 0.005) & (t <= hi + 0.005)][["F1", "F2", "F3"]].to_numpy()
            med = np.median(a, axis=0) if len(a) else np.full(3, np.nan)
            jit = np.median(np.abs(np.diff(a[:, 1]))) if len(a) > 1 else np.nan
            rows.append(
                {
                    "file": f"{d}/{stem}",
                    "word": r.word,
                    "phone": r.phone,
                    "t0": r.t0,
                    "t1": r.t1,
                    "config": be,
                    "F1": med[0],
                    "F2": med[1],
                    "F3": med[2],
                    "jit2": jit,
                    "nfr": len(a),
                }
            )
    for be in ("ff", "cnn"):
        for r in g.itertuples():
            lo, hi = r.t0 + 0.25 * (r.t1 - r.t0), r.t0 + 0.75 * (r.t1 - r.t0)
            p = tmp / "p.csv"
            try:
                formants.estimate(wav, str(p), lo, hi, be)
                e = pd.read_csv(p).iloc[0]
                f = (e.F1, e.F2, e.F3)
            except Exception as ex:  # noqa: BLE001
                print("estimate fail", d, stem, r.t0, be, ex)
                f = (np.nan,) * 3
            rows.append(
                {
                    "file": f"{d}/{stem}",
                    "word": r.word,
                    "phone": r.phone,
                    "t0": r.t0,
                    "t1": r.t1,
                    "config": be,
                    "F1": f[0],
                    "F2": f[1],
                    "F3": f[2],
                    "jit2": np.nan,
                    "nfr": 1,
                }
            )
    print(d, stem, flush=True)
pd.DataFrame(rows).to_csv(O / f"M6_{'_'.join(sys.argv[3:]) or 'all'}.csv", index=False)
