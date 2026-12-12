"""Add a `sites` tier (R, L) to the model talker's MFA TextGrids.

python stimuli/make_sites.py corpus/model [corpus/model_denoised ...]

Vowel tokens are not sites: analyse_vowels.py labels every vowel from stimuli/sentences.txt.
L sites are the ‿ junctions in stimuli/sentences.txt; v2 realises the consonant, v1 does not.
"""

import sys
from pathlib import Path

import parselmouth
from parselmouth.praat import call

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transcript

SITE_TIER = "sites"
REF_RANGES = {"i": ((0, 700), (1500, 3500)), "a": ((450, 1200), (900, 2300)), "u": ((0, 550), (400, 1600))}
MIN_REF = (0.06, 0.04)  # fallback when fewer than 2 tokens reach 60 ms
CEILING = 5500
L_SITES = {sid: [(k, c) for k, _, _, c in js] for sid, js in transcript.junctions().items()}


def tiers(tg):
    out = []
    for t in (1, 2):
        n = call(tg, "Get number of intervals", t)
        out.append(
            [
                (
                    call(tg, "Get start time of interval", t, j),
                    call(tg, "Get end time of interval", t, j),
                    call(tg, "Get label of interval", t, j),
                )
                for j in range(1, n + 1)
            ]
        )
    words = [w for w in out[0] if w[2]]
    phones = [[p for p in out[1] if p[2] and p[0] >= w[0] - 1e-4 and p[1] <= w[1] + 1e-4] for w in words]
    return words, phones


def references(snd, phones, min_dur):
    """references returns (word index, phone index, label, start, end) for plausible a/i/u tokens."""
    formant = snd.to_formant_burg(0.005, 5, CEILING, 0.025, 50.0)
    out = []
    for wi, ph in enumerate(phones):
        for pi, (s, e, lab) in enumerate(ph):
            # MFA's /ɑ/ is /a/ for this talker.
            lab = "a" if lab == "ɑ" else lab
            if lab not in REF_RANGES or e - s < min_dur:
                continue
            q = (e - s) / 4
            f1, f2 = (call(formant, "Get mean", n, s + q, e - q, "hertz") for n in (1, 2))
            (lo1, hi1), (lo2, hi2) = REF_RANGES[lab]
            if lo1 <= f1 <= hi1 and lo2 <= f2 <= hi2:
                out.append((wi, pi, lab, s, e))
    return out


def build(directory):
    for sentence in sorted(L_SITES):
        tgs, data = {}, {}
        for v in ("v1", "v2"):
            p = directory / f"{sentence}_{v}.TextGrid"
            tgs[v] = parselmouth.read(str(p))
            data[v] = tiers(tgs[v])
        if any(
            call(tgs[v], "Get tier name", i) == SITE_TIER
            for v in tgs
            for i in range(1, call(tgs[v], "Get number of tiers") + 1)
        ):
            print(f"{directory}/{sentence}: already has a sites tier, skipped")
            continue

        # R tokens must exist in the same word and phone slot in both versions.
        sounds = {v: parselmouth.Sound(str(directory / f"{sentence}_{v}.wav")) for v in ("v1", "v2")}
        for min_dur in MIN_REF:
            refs = {v: {(r[0], r[1]): r for r in references(sounds[v], data[v][1], min_dur)} for v in sounds}
            shared = sorted(
                refs["v1"].keys() & refs["v2"].keys(),
                key=lambda k: -min(refs[v][k][4] - refs[v][k][3] for v in ("v1", "v2")),
            )
            chosen = []
            for want_new in (True, False):
                for k in shared:
                    if len(chosen) == 3:
                        break
                    labs = {refs["v1"][c][2] for c in chosen}
                    if k not in chosen and (refs["v1"][k][2] not in labs) == want_new:
                        chosen.append(k)
            if len(chosen) >= 2:
                break
        if len(chosen) < 2:
            sys.exit(f"{directory}/{sentence}: only {len(chosen)} usable reference vowels")
        chosen.sort()

        for v in ("v1", "v2"):
            phones = data[v][1]
            ivs = [(refs[v][c][3], refs[v][c][4], f"R{j}={refs[v][c][2]}") for j, c in enumerate(chosen, 1)]
            for j, (wi, cons) in enumerate(L_SITES[sentence], 1):
                s, e = phones[wi][-1][1] - 0.04, phones[wi + 1][0][0] + 0.04
                # Liaison intervals give way to R sites; they are only listening aids.
                for vs, ve, _ in ivs:
                    if vs < e and ve > s:
                        s, e = (max(s, ve), e) if vs <= s else (s, min(e, vs))
                if e - s > 0.01:
                    ivs.append((s, e, f"L{j}={cons if v == 'v2' else '0'}"))
            tg = tgs[v]
            n = call(tg, "Get number of tiers")
            call(tg, "Insert interval tier", n + 1, SITE_TIER)
            for s, e, text in sorted(ivs):
                for t in (s, e):
                    try:
                        call(tg, "Insert boundary", n + 1, t)
                    except parselmouth.PraatError:
                        pass  # shared with a neighbouring site
                call(tg, "Set interval text", n + 1, call(tg, "Get interval at time", n + 1, (s + e) / 2), text)
            call(tg, "Save as text file", str(directory / f"{sentence}_{v}.TextGrid"))
            print(f"{directory.name}/{sentence}_{v}: " + " ".join(t for *_, t in sorted(ivs)))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        build(Path(d))
