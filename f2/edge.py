"""Applies the model-talker band edge (8 kHz round trip, 2950 Hz Hann low-pass) without noise, output 16 kHz.

usage: edge.py SRC_DIR OUT_DIR
"""

import sys
from pathlib import Path

import parselmouth as pm
from parselmouth.praat import call

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.wav")):
    s = pm.Sound(str(f)).convert_to_mono().resample(8000, 50)
    call(s, "Filter (pass Hann band)...", 0, 2950, 100).resample(16000, 50).save(str(out / f.name), "WAV")
    print(f.name)
