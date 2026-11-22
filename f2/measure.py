"""Measures F1-F3 of every vowel token with several formant methods, one CSV per method.

usage: measure.py OUT_DIR METHODS WAV_DIR[:TG_DIR] ...   (METHODS comma list of M1..M5, REF)
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth as pm
from parselmouth.praat import call

VOWELS = {"i", "y", "u", "e", "ø", "o", "ɛ", "œ", "ɔ", "a", "ɑ", "ə", "ɛ̃", "œ̃", "ɔ̃", "ɑ̃"}
STEP = 0.005
CEILINGS = (2750, 3000, 3250, 3500, 4000, 4500, 5000, 5500)
MALE = ("pierre",)


def tokens(tg_path):
    tg = pm.read(str(tg_path))
    names = [call(tg, "Get tier name", i) for i in range(1, call(tg, "Get number of tiers") + 1)]
    pt, wt = names.index("phones") + 1, names.index("words") + 1
    out = []
    for i in range(1, call(tg, "Get number of intervals", pt) + 1):
        ph = call(tg, "Get label of interval", pt, i)
        if ph in VOWELS:
            t0, t1 = call(tg, "Get start time of interval", pt, i), call(tg, "Get end time of interval", pt, i)
            w = call(tg, "Get label of interval", wt, call(tg, "Get interval at time", wt, (t0 + t1) / 2))
            out.append((w, ph, t0, t1))
    return out


def track(fm, t0, t1, lo=0.25, hi=0.75):
    """Formant values F1-F3 at frames inside [lo, hi] of the interval; nan where undefined."""
    d = t1 - t0
    ts = np.arange(t0 + lo * d, t0 + hi * d + 1e-9, STEP)
    a = np.array([[fm.get_value_at_time(k, t) for k in (1, 2, 3)] for t in ts], dtype=float)
    return ts, a.reshape(-1, 3)


def summarise(a):
    with np.errstate(all="ignore"):
        med = np.nanmedian(a, axis=0) if len(a) else np.full(3, np.nan)
        d2 = np.abs(np.diff(a[:, 1])) if len(a) > 1 else np.array([np.nan])
        jit = np.nanmedian(d2) if np.isfinite(d2).any() else np.nan
    return {"F1": med[0], "F2": med[1], "F3": med[2], "jit2": jit, "nfr": int(np.isfinite(a[:, 1]).sum())}


def by_config(snd, toks, configs):
    rows = []
    for cfg, make in configs:
        try:
            fm = make(snd)
        except pm.PraatError:  # Track refuses files where some frame has fewer formants than tracks
            fm = None
        for w, ph, t0, t1 in toks:
            a = track(fm, t0, t1)[1] if fm else np.full((1, 3), np.nan)
            rows.append({"word": w, "phone": ph, "t0": t0, "t1": t1, "config": cfg, **summarise(a)})
    return rows


def m1(snd, toks, _):
    cf = [
        (f"c{c}_n{n}", lambda s, c=c, n=n: s.to_formant_burg(STEP, n, c, 0.025, 50))
        for c in CEILINGS
        for n in (2, 2.5, 3, 3.5, 4, 5)
    ]
    return by_config(snd, toks, cf)


def m2(snd, toks, _):
    cf = [
        (f"c{c}_n{n}", lambda s, c=c, n=n: call(s, "To Formant (robust)...", STEP, n, c, 0.025, 50, 1.5, 5, 1e-6))
        for c in CEILINGS
        for n in (2.5, 3, 3.5, 4, 5)
    ]
    return by_config(snd, toks, cf)


def m3(snd, toks, _):
    base = np.array([550, 1650, 2750, 3850, 4950])

    def make(s, c, n, k, nt):
        return call(s.to_formant_burg(STEP, n, c, 0.025, 50), "Track...", nt, *(base * k), 1.0, 1.0, 1.0)

    cf = [
        (f"c{c}_n{n}_k{k}_t{nt}", lambda s, c=c, n=n, k=k, nt=nt: make(s, c, n, k, nt))
        for c in CEILINGS
        for n in (3, 4, 5)
        for k in (1.0, 1.2)
        for nt in (2, 3)
    ]
    return by_config(snd, toks, cf)


def fasttrack(snd, toks, ceilings, n, tag, nfit=3, fms=None):
    """FastTrack selection (Barreda 2021): per token, the ceiling whose first nfit tracks a cubic fits best."""
    fms = fms or [snd.to_formant_burg(STEP, n, c, 0.025, 50) for c in ceilings]
    rows = []
    for w, ph, t0, t1 in toks:
        best = (np.inf, None, None)
        for c, fm in zip(ceilings, fms):
            ts, a = track(fm, t0, t1, 0.1, 0.9)
            ok = np.isfinite(a[:, :nfit]).all(axis=1)
            if ok.sum() < 5 or np.nanmedian(a[ok, 0]) > 1200:
                continue
            x = (ts[ok] - ts[ok].mean()) / max(np.ptp(ts[ok]), 1e-3)
            err = sum(np.abs(a[ok, k] - np.polyval(np.polyfit(x, a[ok, k], 3), x)).mean() for k in range(nfit))
            if err < best[0]:
                best = (err, c, fm)
        r = {"word": w, "phone": ph, "t0": t0, "t1": t1, "config": tag, "ceiling": best[1], "fit_err": best[0]}
        if best[2] is None:
            r.update({"F1": np.nan, "F2": np.nan, "F3": np.nan, "jit2": np.nan, "nfr": 0})
        else:
            r.update(summarise(track(best[2], t0, t1)[1]))
        rows.append(r)
    return rows


def m4(snd, toks, _):
    ceilings, rows = range(2600, 5501, 100), []
    for n in (2.5, 3, 3.5, 4, 5, 5.5):
        fms = [snd.to_formant_burg(STEP, n, c, 0.025, 50) for c in ceilings]
        for nfit in (2, 3):
            rows += fasttrack(snd, toks, ceilings, n, f"n{n}_f{nfit}", nfit, fms)
    return rows


def ref(snd, toks, stem):
    """Full-band reference: FastTrack default ranges (female 5000-7000, male 4500-6500 Hz), 5.5 formants."""
    lo = 4500 if stem.startswith(MALE) else 5000
    return fasttrack(snd, toks, range(lo, lo + 2001, 100), 5.5, "ft") + by_config(
        snd, toks, [("burg", lambda s: s.to_formant_burg(STEP, 5, lo + 500, 0.025, 50))]
    )


def cepstral_peaks(x, sr, t0, t1, lifter_ms):
    d = t1 - t0
    win, nfft = int(0.025 * sr), 2048
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    specs = []
    for t in np.arange(t0 + 0.25 * d, t0 + 0.75 * d + 1e-9, STEP):
        i = int(t * sr) - win // 2
        seg = x[max(i, 0) : i + win]
        if len(seg) < win:
            continue
        c = np.fft.irfft(np.log(np.abs(np.fft.rfft(seg * np.hamming(win), nfft)) + 1e-9))
        q = int(lifter_ms / 1000 * sr)
        c[q : nfft - q] = 0
        specs.append(np.fft.rfft(c).real)
    f = np.fft.rfftfreq(nfft, 1 / sr)

    def peaks(s):
        k = np.where((s[1:-1] > s[:-2]) & (s[1:-1] > s[2:]) & (f[1:-1] > 200) & (f[1:-1] < 2950))[0] + 1
        fk = f[k]
        f1 = fk[fk <= 1100][:1]
        if not len(f1):
            return np.nan, np.nan, np.nan
        rest = fk[fk > f1[0] + 150]
        return f1[0], rest[0] if len(rest) else np.nan, rest[1] if len(rest) > 1 else np.nan

    if not specs:
        return np.full((0, 3), np.nan), (np.nan, np.nan, np.nan)
    return np.array([peaks(s) for s in specs]), peaks(np.mean(specs, axis=0))


def m5(snd, toks, _):
    x, sr = snd.values[0], snd.sampling_frequency
    rows = []
    for lm in (1.5, 2.0, 3.0):
        for w, ph, t0, t1 in toks:
            fr, avg = cepstral_peaks(x, sr, t0, t1, lm)
            r = {"word": w, "phone": ph, "t0": t0, "t1": t1, "config": f"L{lm}", **summarise(fr)}
            r.update({"F1": avg[0], "F2": avg[1], "F3": avg[2]})
            rows.append(r)
    return rows


METHODS = {"M1": m1, "M2": m2, "M3": m3, "M4": m4, "M5": m5, "REF": ref}


def run(job):
    wav, tg, methods = job
    snd, toks = pm.Sound(str(wav)), tokens(tg)
    out = {}
    for m in methods:
        rows = METHODS[m](snd, toks, wav.stem)
        for r in rows:
            r["file"] = f"{wav.parent.name}/{wav.stem}"
        out[m] = rows
    return out


if __name__ == "__main__":
    out_dir, methods = Path(sys.argv[1]), sys.argv[2].split(",")
    jobs = []
    for spec in sys.argv[3:]:
        wd, _, td = spec.partition(":")
        for wav in sorted(Path(wd).glob("*.wav")):
            jobs.append((wav, Path(td or wd) / f"{wav.stem}.TextGrid", methods))
    with Pool(6) as p:
        res = p.map(run, jobs)
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in methods:
        df = pd.DataFrame([r for d in res for r in d[m]])
        cols = ["file", "word", "phone", "t0", "t1", "config"]
        df[cols + [c for c in df.columns if c not in cols]].to_csv(out_dir / f"{m}.csv", index=False)
        print(m, len(df))
