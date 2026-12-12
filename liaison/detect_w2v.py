"""D2 liaison detector: wav2vec2 espeak phone posteriors in the junction window from the D1 alignment.

usage: detect_w2v.py W2V_NPZ ALIGNED_DIR OUT_CSV
Window = midpoint of word 1's last vowel to midpoint of word 2's first vowel, so it holds the consonant
whichever word MFA attached it to. Scores: max posterior of the liaison consonant; greedy CTC path contains it.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import parselmouth as pm
from parselmouth.praat import call

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_mfa import JUNCTIONS, sentence_of

HOP = 0.02
VOWELS = set("aeiouyøœəɛɔɑ") | {"ɑ̃", "ɛ̃", "ɔ̃", "œ̃"}
# espeak affricate ts is how the recogniser often spells a /t/ before a front vowel.
ALIASES = {"t": ["t", "ts"], "z": ["z"], "p": ["p"]}


def intervals(tg, tier):
    n = call(tg, "Get number of intervals", tier)
    return [
        (
            call(tg, "Get start time of interval", tier, i),
            call(tg, "Get end time of interval", tier, i),
            call(tg, "Get label of interval", tier, i),
        )
        for i in range(1, n + 1)
    ]


def mid(p):
    return (p[0] + p[1]) / 2


def main(npz, aligned, out_csv):
    d = np.load(npz)
    vocab = json.loads(str(d["vocab"]))
    rows = []
    for tg_path in sorted(Path(aligned).rglob("*.TextGrid")):
        spk, sid = tg_path.parent.name, sentence_of(tg_path.stem)
        lp = d[f"{spk}/{tg_path.stem}"].astype(float)
        post = np.exp(lp)
        greedy = lp.argmax(1)
        tg = pm.read(str(tg_path))
        names = [call(tg, "Get tier name", i) for i in range(1, call(tg, "Get number of tiers") + 1)]
        words = [w for w in intervals(tg, names.index("words") + 1) if w[2]]
        phones = [p for p in intervals(tg, names.index("phones") + 1) if p[2]]
        used = set()
        for w1, w2, c in JUNCTIONS[sid]:
            k = next(
                i
                for i, w in enumerate(words)
                if w[2] == w1 and i + 1 < len(words) and words[i + 1][2] == w2 and i not in used
            )
            used.add(k)
            v1 = [p for p in phones if p[0] >= words[k][0] - 1e-4 and p[1] <= words[k][1] + 1e-4 and p[2] in VOWELS]
            v2 = [
                p
                for p in phones
                if p[0] >= words[k + 1][0] - 1e-4 and p[1] <= words[k + 1][1] + 1e-4 and p[2] in VOWELS
            ]
            a, b = int(mid(v1[-1]) / HOP), int(np.ceil(mid(v2[0]) / HOP))
            ids = [vocab.index(s) for s in ALIASES[c]]
            pc = post[a : b + 1, ids].sum(1)
            path = [vocab[i] for i in greedy[a : b + 1] if vocab[i] != "<pad>"]
            rows.append(
                {
                    "speaker": spk,
                    "file": tg_path.stem,
                    "sentence": sid,
                    "junction": f"{w1}_{w2}",
                    "consonant": c,
                    "d2_post": round(float(pc.max()), 4),
                    "d2_greedy": int(any(s in ALIASES[c] for s in path)),
                    "win_ms": round((b + 1 - a) * HOP * 1000),
                    "path": " ".join(path),
                }
            )
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(len(rows), "junctions")


if __name__ == "__main__":
    main(*sys.argv[1:])
