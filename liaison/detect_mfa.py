"""D1 liaison detector: MFA aligns with and without the liaison consonant on word 1; the chosen pronunciation is the label.

usage: detect_mfa.py prepare WORK SPEAKER=WAV_DIR ...   (writes WORK/corpus, WORK/liaison.dict)
       detect_mfa.py read WORK OUT_CSV                   (after: mfa align WORK/corpus WORK/liaison.dict french_mfa WORK/aligned;
                                                           Docker wrapper: keep WORK under the current directory)
"""

import csv
import re
import shutil
import sys
from pathlib import Path

import parselmouth as pm
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parent.parent
BASE = Path.home() / "Documents/MFA/pretrained_models/dictionary/french_mfa.dict"
sys.path.insert(0, str(ROOT / "stimuli"))
import transcript

# (word 1, word 2, liaison consonant) per sentence; v2 of the model talker realises all, v1 none.
JUNCTIONS = {sid: [(a, b, c) for _, a, b, c in js] for sid, js in transcript.junctions().items()}


def sentence_of(stem):
    return re.search(r"S\d\d", stem).group(0)


def prepare(work, specs):
    corpus = work / "corpus"
    shutil.rmtree(corpus, ignore_errors=True)
    for spec in specs:
        spk, _, wd = spec.partition("=")
        (corpus / spk).mkdir(parents=True)
        for w in sorted(Path(wd).glob("*.wav")):
            sid = sentence_of(w.stem)
            if sid not in JUNCTIONS:
                continue
            shutil.copy(w, corpus / spk / w.name)
            (corpus / spk / f"{w.stem}.lab").write_text((ROOT / "corpus/model" / f"{sid}_v1.lab").read_text())
    base = BASE.read_text().splitlines()
    first = {}
    for line in base:
        f = line.split("\t")
        first.setdefault(f[0], f)
    extra = set()
    for js in JUNCTIONS.values():
        for w1, w2, c in js:
            for f in [l.split("\t") for l in base if l.startswith(w1 + "\t")]:
                extra.add("\t".join(f[:-1] + [f[-1] + " " + c]))
            # MFA may resyllabify the consonant onto word 2, so word 2 also gets a consonant-initial variant.
            for f in [l.split("\t") for l in base if l.startswith(w2 + "\t")]:
                extra.add("\t".join(f[:-1] + [c + " " + f[-1]]))
    (work / "liaison.dict").write_text("\n".join(base + sorted(extra)) + "\n")
    print(len(extra), "liaison variants added")


def read(work, out_csv):
    rows = []
    for tg_path in sorted((work / "aligned").rglob("*.TextGrid")):
        sid = sentence_of(tg_path.stem)
        tg = pm.read(str(tg_path))
        names = [call(tg, "Get tier name", i) for i in range(1, call(tg, "Get number of tiers") + 1)]
        wt, pt = names.index("words") + 1, names.index("phones") + 1
        words = [
            (
                call(tg, "Get start time of interval", wt, i),
                call(tg, "Get end time of interval", wt, i),
                call(tg, "Get label of interval", wt, i),
            )
            for i in range(1, call(tg, "Get number of intervals", wt) + 1)
        ]
        words = [w for w in words if w[2]]
        phones = [
            (
                call(tg, "Get start time of interval", pt, j),
                call(tg, "Get end time of interval", pt, j),
                call(tg, "Get label of interval", pt, j),
            )
            for j in range(1, call(tg, "Get number of intervals", pt) + 1)
        ]
        used = set()
        for w1, w2, c in JUNCTIONS[sid]:
            k = next(
                i
                for i, w in enumerate(words)
                if w[2] == w1 and i + 1 < len(words) and words[i + 1][2] == w2 and i not in used
            )
            used.add(k)
            a, b, _ = words[k]
            ph = [p for p in phones if p[0] >= a - 1e-4 and p[1] <= b + 1e-4 and p[2]]
            a2, b2, _ = words[k + 1]
            ph2 = [p for p in phones if p[0] >= a2 - 1e-4 and p[1] <= b2 + 1e-4 and p[2]]
            seg = ph[-1] if ph[-1][2] == c else ph2[0]
            hit = seg[2] == c
            rows.append(
                {
                    "speaker": tg_path.parent.name,
                    "file": tg_path.stem,
                    "sentence": sid,
                    "junction": f"{w1}_{w2}",
                    "consonant": c,
                    "d1_detected": int(hit),
                    "cons_dur_ms": round((seg[1] - seg[0]) * 1000) if hit else 0,
                    "phones": " ".join(p[2] for p in ph) + " | " + " ".join(p[2] for p in ph2),
                }
            )
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(len(rows), "junctions")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]), sys.argv[3:])
    else:
        read(Path(sys.argv[2]), Path(sys.argv[3]))
