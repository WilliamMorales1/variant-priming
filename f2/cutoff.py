"""Prints the long-term spectrum edge of each corpus directory (frequency where level falls 30 dB below 2-2.7 kHz)."""

import glob
import sys

import numpy as np
import parselmouth as pm

for d in sys.argv[1:]:
    acc = None
    for f in sorted(glob.glob(d + "/*.wav")):
        s = pm.Sound(f)
        x = s.values[0]
        sr = s.sampling_frequency
        n = 1024
        fr = np.lib.stride_tricks.sliding_window_view(x, n)[::256] * np.hanning(n)
        P = (np.abs(np.fft.rfft(fr, axis=1)) ** 2).mean(0)
        acc = P if acc is None else acc + P
    fq = np.fft.rfftfreq(n, 1 / sr)
    L = 10 * np.log10(acc + 1e-30)
    ref = L[(fq > 2000) & (fq < 2700)].mean()
    edge = fq[(fq > 2000) & (L < ref - 30)][0]
    print(
        d,
        f"edge {edge:.0f} Hz",
        " ".join(f"{int(a)}:{L[(fq >= a) & (fq < a + 100)].mean() - ref:.0f}" for a in range(2500, 3600, 100)),
    )
