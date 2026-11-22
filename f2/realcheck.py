"""Real-data per-phoneme F1/F2 medians and cross-method agreement for the top configs, as markdown."""

import itertools

import pandas as pd

R = "results/f2_methods"
print("## Real data checks")
C = [
    ("audiosr", "M4", "n3_f2"),
    ("audiosr", "M1", "c3500_n3.5"),
    ("demucs", "M4", "n3.5_f2"),
    ("original", "M4", "n3.5_f2"),
    ("original", "M1", "c3500_n3.5"),
    ("original", "M1", "c2750_n2.5"),
    ("denoised", "M4", "n2.5_f2"),
    ("denoised", "M1", "c2750_n2.5"),
]
D = {}
for a, m, c in C:
    d = pd.read_csv(f"{R}/{a}/{m}.csv")
    d = d[d.config == c].copy()
    d["talker"] = d.file.str.split("/").str[0].str.replace("_denoised", "")
    d["stem"] = d.file.str.split("/").str[-1]
    d["t0"] = d.t0.round(3)
    D[(a, m, c)] = d
    print(f"\n### {a} {m} {c}: median Hz per phone (MFA label)\n")
    print(
        d.pivot_table(index="talker", columns="phone", values=["F1", "F2"], aggfunc="median")
        .round(0)
        .T.unstack(0)
        .to_markdown()
    )
print(
    "\n### Cross-method agreement on real tokens\n\n| A | B | median abs dF2 Hz | share > 200 Hz |\n|---|---|---|---|"
)
for x, y in itertools.combinations(C, 2):
    j = D[x].merge(D[y], on=["talker", "stem", "t0"])
    e = (j.F2_x - j.F2_y).abs()
    print(f"| {' '.join(x)} | {' '.join(y)} | {e.median():.0f} | {(e > 200).mean():.2f} |")
