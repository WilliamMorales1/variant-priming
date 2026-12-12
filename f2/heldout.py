"""Leave-one-voice-out config choice: pick best config on two synthetic voices, score on the third."""

from pathlib import Path

import pandas as pd

R = "results/f2_methods"
CHOSEN = ("audiosr", "M4", "n3_f2")
ref = pd.read_csv(f"{R}/synth/ref/REF.csv")
ref = ref[ref.config == "ft"]
ref = ref.assign(stem=ref.file.str.split("/").str[-1], t0=ref.t0.round(3))[["stem", "t0", "F2"]]
rows = []
for audio in ("original", "denoised", "dfn", "demucs", "audiosr"):
    for m in ("M1", "M2", "M4", "M6", "M7"):
        if not Path(f"{R}/synth/{audio}/{m}.csv").exists():
            continue
        d = pd.read_csv(f"{R}/synth/{audio}/{m}.csv")
        d = d.assign(stem=d.file.str.split("/").str[-1], t0=d.t0.round(3)).merge(
            ref, on=["stem", "t0"], suffixes=("", "_ref")
        )
        d["e"] = (d.F2 - d.F2_ref).abs()
        d["voice"] = d.stem.str.split("_").str[0]
        d["nasal"] = d.phone.str.len() > 1
        rows.append(d.assign(audio=audio, method=m))
d = pd.concat(rows)
real = pd.read_csv(f"{R}/grid.csv")
ok = set(zip(real.audio, real.method, real.config, real["pass"]))
passing = {(a, m, c) for a, m, c, p in ok if p}
d = d[[k in passing for k in zip(d.audio, d.method, d.config)]]
print(
    "## Leave-one-voice-out config choice (passing configs only)\n\n| held-out voice | chosen on other two | test median abs dF2 Hz | oral | gross > 300 Hz |\n|---|---|---|---|---|"
)
for v in sorted(d.voice.unique()):
    tr = d[d.voice != v].groupby(["audio", "method", "config"]).e.median().idxmin()
    te = d[(d.voice == v) & (d.audio == tr[0]) & (d.method == tr[1]) & (d.config == tr[2])]
    print(
        f"| {v} | {' '.join(tr)} | {te.e.median():.0f} | {te[~te.nasal].e.median():.0f} | {(te.e.fillna(1e9) > 300).mean():.2f} |"
    )
top = d.groupby(["audio", "method", "config"]).e.median().nsmallest(4).index
print(
    "\n| candidate | "
    + " | ".join(sorted(d.voice.unique()))
    + " | gross > 300 Hz |\n|---" * 1
    + "|---" * (d.voice.nunique() + 1)
    + "|"
)
for k in top:
    t = d[(d.audio == k[0]) & (d.method == k[1]) & (d.config == k[2])]
    pv = t.groupby("voice").e.median().round(0).astype(int)
    print(f"| {' '.join(k)} | " + " | ".join(map(str, pv)) + f" | {(t.e.fillna(1e9) > 300).mean():.3f} |")
best = d[(d.audio == CHOSEN[0]) & (d.method == CHOSEN[1]) & (d.config == CHOSEN[2])]
print(
    f"\nChosen config ({' '.join(CHOSEN)}) gross > 300 Hz: oral {(best[~best.nasal].e > 300).mean():.3f}, nasal {(best[best.nasal].e > 300).mean():.3f}; reference missing {best.F2_ref.isna().mean():.3f}."
)
