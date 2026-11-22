"""Writes band-limited, noisy copies of the synthetic corpus that mimic the model talker recordings."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import parselmouth as pm
from parselmouth.praat import call

SPREAD_DB = 40.7  # corpus/model noise floor (p5 frame energy) sits this far below p95
src, root = Path(sys.argv[1]), Path(sys.argv[2])
orig, den = root / "original", root / "denoised"
for d in (orig, den):
    d.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
for f in sorted(src.glob("*.wav")):
    # 8 kHz round trip plus a 2950 Hz Hann edge reproduces the corpus/model rolloff (-15 dB 2900, -33 dB 3000 Hz).
    x = pm.Sound(str(f)).resample(8000, 50).values[0]
    fr = 160
    e = np.array([np.mean(x[i : i + fr] ** 2) for i in range(0, len(x) - fr, fr)])
    p95 = np.percentile(e[e > 0], 95)
    x = x + rng.normal(0, np.sqrt(p95 * 10 ** (-SPREAD_DB / 10)), len(x))
    s = call(pm.Sound(x, 8000), "Filter (pass Hann band)...", 0, 2950, 100)
    s.resample(16000, 50).save(str(orig / f.name), "WAV")
    subprocess.run(
        [
            os.environ.get("FFMPEG", "ffmpeg"),
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(orig / f.name),
            "-af",
            "highpass=f=60,afftdn=nr=10:nf=-55:nt=w:tn=1:tr=1",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(den / f.name),
        ],
        check=True,
    )
print("ok")
