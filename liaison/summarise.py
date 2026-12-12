"""Scores D1 and D2 on model junctions, labels participant junctions with D2 (best on the model talker), writes SUMMARY.md.

usage: summarise.py D1_CSV D2_CSV PART_SITES_CSV OUT_DIR
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DRAWS = 20000
KEY = ["speaker", "file", "sentence", "junction", "consonant"]
d1, d2, sites, out = (pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), pd.read_csv(sys.argv[3]), Path(sys.argv[4]))
d = d1.merge(d2[KEY + ["d2_post", "d2_greedy", "path"]], on=KEY, how="outer", validate="1:1")
d = d.rename(columns={"phones": "d1_phones", "path": "d2_path"})
d["d2_detected"] = d.d2_greedy
d["truth"] = (d.file.str[-2:] == "v2").astype(int)
m = d[d.speaker != "part"].copy()


def acc(g, col):
    hit, fa = g[g.truth == 1][col].sum(), g[g.truth == 0][col].sum()
    return pd.Series(
        {
            "n": len(g),
            "correct": int((g[col] == g.truth).sum()),
            "acc": f"{(g[col] == g.truth).mean():.2f}",
            "hit_v2": hit,
            "n_v2": (g.truth == 1).sum(),
            "false_alarm_v1": fa,
            "n_v1": (g.truth == 0).sum(),
        }
    )


def auc(g):
    pos, neg = g[g.truth == 1].d2_post.to_numpy(), g[g.truth == 0].d2_post.to_numpy()
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


tabs = {
    c: (
        m.groupby("speaker").apply(acc, c, include_groups=False),
        m[m.speaker == "model"].groupby("consonant").apply(acc, c, include_groups=False),
    )
    for c in ["d1_detected", "d2_detected"]
}
aucs = m.groupby("speaker").apply(auc, include_groups=False)
miss = m[(m.speaker == "model") & (m.truth == 1) & (m.d2_detected == 0)][
    ["file", "junction", "consonant", "d2_post", "d2_path"]
]

p = d[d.speaker == "part"].copy()
p["phase"] = p.file.str.split("_").str[0]
lsite = sites[sites.kind == "L"].copy()
lsite["junction"] = lsite.site.str.split(":").str[1]
lsite["d4_dtw"] = lsite.delta_v1_minus_v2
p = p.merge(lsite[["sentence", "phase", "junction", "d4_dtw"]], on=["sentence", "phase", "junction"], how="left")
p["d4_detected"] = (p.d4_dtw > 0).astype(int)
p["liaison_detected"] = np.where(p.d2_detected == 1, "+", "-")
p = p.drop(columns=["speaker", "truth"])
p.to_csv(out / "participant_liaison.csv", index=False)

w = p.pivot_table(index=["sentence", "junction"], columns="phase", values=["d1_detected", "d2_detected", "d4_dtw"])
w.columns = [f"{a}_{b}" for a, b in w.columns]
for c in ["d1", "d2"]:
    w[f"{c}_change"] = w[f"{c}_detected_after"] - w[f"{c}_detected_before"]
w["d4_change"] = w.d4_dtw_after - w.d4_dtw_before


def signflip(x):
    """signflip is exact over all 2^n sign patterns for n <= 16, else Monte Carlo."""
    x = np.asarray(x, float)
    if len(x) <= 16:
        s = np.array(list(itertools.product([-1.0, 1.0], repeat=len(x))))
    else:
        s = np.random.default_rng(0).choice([-1.0, 1.0], size=(DRAWS, len(x)))
    return float((np.abs((s * x).mean(axis=1)) >= abs(x.mean()) - 1e-12).mean())


rows = []
for c, name in [("d2", "D2 (primary)"), ("d1", "D1")]:
    ch = w[f"{c}_change"]
    rows += [
        (f"{name} detected, before", f"{int(w[f'{c}_detected_before'].sum())}/{len(w)}", ""),
        (f"{name} detected, after", f"{int(w[f'{c}_detected_after'].sum())}/{len(w)}", ""),
        (f"{name} change (after - before)", f"+{int((ch > 0).sum())} / -{int((ch < 0).sum())}", f"{signflip(ch):.3f}"),
    ]
rows.append(
    (
        "D4 DTW change, mean",
        f"{w.d4_change.mean():+.3f} ({int((w.d4_change > 0).sum())}/{len(w)} > 0)",
        f"{signflip(w.d4_change):.3f}",
    )
)
agree = pd.crosstab([p.phase, p.d2_detected.rename("D2")], p.d1_detected.rename("D1"))

with open(out / "SUMMARY.md", "w") as f:
    f.write("# Liaison detector (Phase 3b)\n\n")
    f.write(
        "Truth: model talker v1 = no liaison, v2 = liaison at every junction (`stimuli/sentences.txt`). "
        "model_alt truth assumed the same, unverified.\n\n"
    )
    f.write("Chosen: D2 (most correct on model talker, no fitted parameters). Participant `liaison_detected` = D2.\n\n")
    f.write("## D2: wav2vec2 phone recogniser (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`)\n\n")
    f.write(
        "Window: midpoint of word 1 last vowel to midpoint of word 2 first vowel (D1 alignment). "
        "Detected = greedy CTC path in window holds the consonant (/t/ also as espeak `ts`).\n\n"
    )
    f.write(tabs["d2_detected"][0].to_markdown() + "\n\n")
    f.write(
        "AUC of max consonant posterior in window: "
        + ", ".join(f"{k} {v:.2f}" for k, v in aucs.items())
        + ".\n\nPer consonant, model talker:\n\n"
    )
    f.write(tabs["d2_detected"][1].to_markdown() + "\n\n")
    f.write(
        "Model talker v2 misses (greedy path in window):\n\n"
        + miss.to_markdown(index=False, floatfmt=".3f")
        + "\n\n`pas_encore`: full-utterance decode has z at 4.64 s; MFA places `pas` at 4.65 s, so the window "
        "misses it. Other two: no consonant decoded near the junction; unverified whether the model talker "
        "realised these liaisons.\n\n"
    )
    f.write("## D1: MFA with/without liaison consonant (word 1 coda or word 2 onset)\n\n")
    f.write(tabs["d1_detected"][0].to_markdown() + "\n\nPer consonant, model talker:\n\n")
    f.write(tabs["d1_detected"][1].to_markdown() + "\n\n")
    f.write(
        "First D1 version (word 1 coda only, 2026-11-21 junction set with peuvent_aller, no pendant_une): "
        "model 19/28 correct (v2 hits 9/14, v1 false alarms 4/14).\n\n"
    )
    f.write(
        "## Not run\n\n- D3 junction classifier: not run (26 model junctions too few to train and test).\n"
        "- D4 DTW: no held-out validation possible (model v1/v2 are its own references; model_alt truth unknown). "
        "Input-sensitive: on the 13 junctions kept from the 2026-11-21 set, mean change +0.090 from 16 kHz wavs "
        "vs +0.037 from the 24 kHz wavs used now.\n\n"
    )
    f.write("## Participant (heard v2)\n\n| measure | value | p (sign-flip, exact) |\n|---|---|---|\n")
    f.write("".join(f"| {a} | {b} | {c} |\n" for a, b, c in rows))
    f.write("\nD1 vs D2 per junction reading:\n\n" + agree.to_markdown() + "\n")
print((out / "SUMMARY.md").read_text())
