#!/usr/bin/env python3
"""Project the model talker's R (reference vowel) and L (liaison) sites onto participant recordings by MFCC DTW.

Corpus layout (see README.md):
    corpus/model/<sentence>_<version>.wav + .TextGrid   (two versions per sentence)
    corpus/participants/<participant>_<sentence>_<version>.wav (version = the one heard)
    corpus/speakers.csv                                    (optional formant ceilings)
"""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call

SITE_TIER = "sites"
MODEL_SPEAKER = "model"
# Searched per speaker unless speakers.csv fixes one (Escudero et al. 2009).
CEILINGS = tuple(range(4500, 6501, 250))
MIN_REFERENCES = 2
# Loose F1 and F2 ranges (Hz) for reference vowels: male and female voices, coarticulated /u/.
REFERENCE_RANGES = {"i": ((0, 700), (1500, 3500)), "a": ((450, 1200), (900, 2300)), "u": ((0, 550), (400, 1600))}
BAND = 0.25
SILENCE_DB = 35.0
EDGE = 0.05
PAUSE = 0.25
MIN_SITE = 0.01

TALKER_RE = re.compile(r"^(?P<sentence>[^_]+)_(?P<version>[^_]+)$")
PARTICIPANT_RE = re.compile(r"^(?P<participant>[^_]+)_(?P<sentence>[^_]+)_(?P<version>[^_]+)$")


def is_reference(site_id):
    return site_id[:1].upper() == "R"


def read_sites(path):
    tg = parselmouth.read(str(path))
    tier = next(
        (i for i in range(1, call(tg, "Get number of tiers") + 1) if call(tg, "Get tier name", i) == SITE_TIER), None
    )
    if tier is None or not call(tg, "Is interval tier", tier):
        sys.exit(f"{path}: needs an interval tier named '{SITE_TIER}'")
    sites = {}
    for i in range(1, call(tg, "Get number of intervals", tier) + 1):
        label = call(tg, "Get label of interval", tier, i).strip()
        if not label:
            continue
        site_id, _, value = label.partition("=")
        sites[site_id.strip()] = {
            "value": value.strip(),
            "start": call(tg, "Get start time of interval", tier, i),
            "end": call(tg, "Get end time of interval", tier, i),
        }
    return sites


def write_sites(path, duration, sites):
    tg = call("Create TextGrid", 0.0, duration, SITE_TIER, "")
    for site_id, s in sorted(sites.items(), key=lambda kv: kv[1]["start"]):
        for t in (s["start"], s["end"]):
            try:
                call(tg, "Insert boundary", 1, t)
            except parselmouth.PraatError:
                pass  # boundary already shared with a neighbouring site
        interval = call(tg, "Get interval at time", 1, (s["start"] + s["end"]) / 2)
        call(tg, "Set interval text", 1, interval, f"{site_id}={s['value']}")
    call(tg, "Save as text file", str(path))


def mfcc(sound):
    m = sound.to_mfcc(12, 0.015, 0.01)
    cep = m.to_array()[1:]
    return np.vstack([cep, np.gradient(cep, axis=1)]).T, m.xs()


def speech_frames(times, level):
    """speech_frames returns the frame indices kept for alignment: the speech span minus long pauses."""
    speech = level > level.max() - SILENCE_DB
    idx = np.flatnonzero(speech)
    # A margin keeps quiet onsets and offsets (voiceless fricatives, released stops).
    keep = (times >= times[idx[0]] - EDGE) & (times <= times[idx[-1]] + EDGE)
    run_start = None
    for i in range(idx[0], idx[-1] + 2):
        if i <= idx[-1] and not speech[i]:
            run_start = i if run_start is None else run_start
        elif run_start is not None:
            inner = (times >= times[run_start] + EDGE) & (times <= times[i - 1] - EDGE)
            if times[i - 1] - times[run_start] >= PAUSE:
                keep &= ~inner
            run_start = None
    return np.flatnonzero(keep)


class Recording:
    """Recording caches the analyses of one wav file."""

    def __init__(self, wav):
        self.sound = parselmouth.Sound(str(wav)).convert_to_mono()
        self.duration = self.sound.get_total_duration()
        self._intensity = None
        self._formants = {}
        self._features = {}

    def vowel(self, site, ceiling):
        """vowel returns mean F1 and F2 (Hz) over the central half of the site."""
        if ceiling not in self._formants:
            self._formants[ceiling] = self.sound.to_formant_burg(0.005, 5, ceiling, 0.025, 50.0)
        # The same central half in model talker and participant keeps consonant transitions matched (same
        # word), so they cancel. Each token's steadiest half scored worse (44 vs 52/80): it measured
        # different parts of the vowel in different speakers. A frame median also scored worse.
        q = (site["end"] - site["start"]) / 4
        return tuple(
            call(self._formants[ceiling], "Get mean", n, site["start"] + q, site["end"] - q, "hertz") for n in (1, 2)
        )

    def features(self, extractor):
        """features returns per-utterance normalised frames, their times and the aligned frames."""
        if extractor not in self._features:
            if self._intensity is None:
                self._intensity = self.sound.to_intensity(75.0, 0.005)
            feats, times = extractor(self.sound)
            level = np.interp(times, self._intensity.xs(), self._intensity.values[0])
            keep = speech_frames(times, level)
            # Mean/variance normalisation removes much of the speaker difference.
            mu, sd = feats[keep].mean(axis=0), feats[keep].std(axis=0) + 1e-8
            self._features[extractor] = ((feats - mu) / sd, times, keep)
        return self._features[extractor]

    def speech(self):
        feats, times, keep = self.features(mfcc)
        return feats[keep], times[keep]


def dtw_path(x, y):
    """dtw_path returns the best banded DTW path between frame sequences x and y and its mean cost."""
    n, m = len(x), len(y)
    cost = np.sqrt(((x[:, None, :] - y[None, :, :]) ** 2).sum(axis=-1))
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    width = max(BAND * max(n, m), abs(n - m)) + 1
    for i in range(1, n + 1):
        centre = i * m / n
        for j in range(max(1, int(centre - width)), min(m, int(centre + width)) + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
    path, i, j = [], n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = int(np.argmin([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]]))
        i, j = (i - 1, j - 1) if step == 0 else (i - 1, j) if step == 1 else (i, j - 1)
    path.reverse()
    return np.array(path), float(acc[n, m]) / len(path)


def project_sites(talker, talker_sites, participant):
    """project_sites maps the model talker's site intervals onto the participant recording."""
    (tx, tt), (sx, st) = talker.speech(), participant.speech()
    path, cost = dtw_path(tx, sx)
    t_times, s_times = tt[path[:, 0]], st[path[:, 1]]
    # Average participant times per model-talker frame so the mapping is a function.
    uniq = np.unique(t_times)
    mapped = np.array([s_times[t_times == t].mean() for t in uniq])
    projected = {}
    for site_id, s in talker_sites.items():
        start = min(max(0.0, float(np.interp(s["start"], uniq, mapped))), participant.duration - MIN_SITE)
        end = min(max(float(np.interp(s["end"], uniq, mapped)), start + MIN_SITE), participant.duration)
        projected[site_id] = {"value": "?", "start": start, "end": end}
    return projected, cost


def project_both(versions, participant):
    """project_both averages the projections from both model versions."""
    # Projecting from the heard version alone pulled vowels toward it, even for non-imitators.
    (pa, ca), (pb, cb) = (project_sites(rec, sites, participant) for rec, sites in versions)
    projected = {}
    for k in pa.keys() & pb.keys():
        start = (pa[k]["start"] + pb[k]["start"]) / 2
        end = max((pa[k]["end"] + pb[k]["end"]) / 2, start + MIN_SITE)
        projected[k] = {"value": "?", "start": start, "end": end}
    return projected, (ca + cb) / 2


def load_ceilings(corpus):
    path = corpus / "speakers.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["speaker"]: float(row["formant_ceiling"]) for row in csv.DictReader(f)}


def load_talker(corpus):
    talker = {}
    for wav in sorted((corpus / "model").glob("*.wav")):
        m = TALKER_RE.match(wav.stem)
        tg = wav.with_suffix(".TextGrid")
        if not m:
            sys.exit(f"{wav.name}: expected <sentence>_<version>.wav")
        if not tg.exists():
            sys.exit(f"{wav.name}: missing {tg.name}")
        talker.setdefault(m["sentence"], {})[m["version"]] = (Recording(wav), read_sites(tg))
    for sentence, versions in talker.items():
        if len(versions) != 2:
            sys.exit(f"sentence {sentence}: need exactly 2 model versions, found {sorted(versions)}")
        (a, (_, sa)), (b, (_, sb)) = versions.items()
        if sa.keys() != sb.keys():
            print(
                f"warning: {sentence}: sites differ between {a} and {b}; using {sorted(sa.keys() & sb.keys())}",
                file=sys.stderr,
            )
        n_ref = sum(is_reference(k) for k in sa.keys() & sb.keys())
        if n_ref < MIN_REFERENCES:
            sys.exit(
                f"sentence {sentence}: has {n_ref} R sites, needs {MIN_REFERENCES} "
                f"(2-3 clear a/i/u vowels per sentence)"
            )
    return talker


def plausible_reference(label, f1, f2, where=None):
    """plausible_reference reports whether a reference vowel's formants fit its label."""
    if math.isnan(f1) or math.isnan(f2):
        return False
    ranges = REFERENCE_RANGES.get(label)
    ok = ranges is None or all(lo <= f <= hi for f, (lo, hi) in zip((f1, f2), ranges))
    if not ok and where:
        # Usually a misplaced interval or a formant-tracking error; one such token skews Lobanov.
        print(f"drop reference {where}={label}: F1={f1:.0f} F2={f2:.0f} Hz", file=sys.stderr)
    return ok


def choose_ceiling(refs, targets=None):
    """choose_ceiling picks the ceiling that makes each reference vowel's tokens most consistent.

    With targets (the model talker's log formants per site), each token is compared with the model talker's
    token of the same word, so the neighbouring consonants' effect cancels.
    """
    best, best_score = CEILINGS[len(CEILINGS) // 2], math.inf
    for ceiling in CEILINGS:
        by_label, bad = {}, 0
        for rec, site, label, key in refs:
            f = rec.vowel(site, ceiling)
            if plausible_reference(label, *f) and (targets is None or key in targets):
                by_label.setdefault(label, []).append(np.log(f) - (targets[key] if targets is not None else 0))
            else:
                bad += 1
        # Log formants make the spread scale-free; implausible tokens count as large errors.
        spread = sum(((np.array(v) - np.mean(v, axis=0)) ** 2).sum() for v in by_label.values())
        score = (spread + bad) / max(len(refs), 1)
        if score < best_score:
            best, best_score = ceiling, score
    return best


def analyse(corpus, out):
    fixed = load_ceilings(corpus)
    talker = load_talker(corpus)
    out.mkdir(parents=True, exist_ok=True)

    participants = []
    for wav in sorted((corpus / "participants").glob("*.wav")):
        m = PARTICIPANT_RE.match(wav.stem)
        if not m:
            print(f"skip {wav.name}: expected <participant>_<sentence>_<version>.wav", file=sys.stderr)
            continue
        participant, sentence, heard = m["participant"], m["sentence"], m["version"]
        if sentence not in talker or heard not in talker[sentence]:
            print(f"skip {wav.name}: no model version {sentence}_{heard}", file=sys.stderr)
            continue
        other = next(v for v in talker[sentence] if v != heard)
        rec = Recording(wav)
        manual = wav.with_suffix(".TextGrid")
        if manual.exists():
            sites, source, cost = read_sites(manual), "manual", math.nan
        else:
            sites, cost = project_both([talker[sentence][heard], talker[sentence][other]], rec)
            source = "auto"
            write_sites(wav.with_suffix(".auto.TextGrid"), rec.duration, sites)
        participants.append(
            {
                "participant": participant,
                "sentence": sentence,
                "heard": heard,
                "other": other,
                "rec": rec,
                "sites": sites,
                "textgrid": source,
                "align_cost": cost,
                "file": wav.stem,
            }
        )

    # Reference tokens per speaker: (recording, site, label, (sentence, site id), where).
    refs = {}
    for sentence, versions in talker.items():
        for version, (rec, sites) in versions.items():
            for k, s in sites.items():
                if is_reference(k):
                    refs.setdefault(MODEL_SPEAKER, []).append(
                        (rec, s, s["value"], (sentence, k), f"{sentence}_{version}:{k}")
                    )
    for st in participants:
        sh = talker[st["sentence"]][st["heard"]][1]
        for k, s in st["sites"].items():
            if is_reference(k) and k in sh:
                refs.setdefault(st["participant"], []).append(
                    (st["rec"], s, sh[k]["value"], (st["sentence"], k), f"{st['file']}:{k}")
                )
    ceilings, kept = {}, {}

    def keep_references(speaker):
        kept[speaker] = []
        for rec, s, label, key, where in refs[speaker]:
            f1, f2 = rec.vowel(s, ceilings[speaker])
            if plausible_reference(label, f1, f2, where):
                kept[speaker].append((label, key, np.array([f1, f2])))

    if MODEL_SPEAKER in refs:
        ceilings[MODEL_SPEAKER] = fixed.get(MODEL_SPEAKER) or choose_ceiling([t[:4] for t in refs[MODEL_SPEAKER]])
        keep_references(MODEL_SPEAKER)
    targets = {}
    for _, key, f in kept.get(MODEL_SPEAKER, []):
        targets.setdefault(key, []).append(np.log(f))
    targets = {key: np.mean(v, axis=0) for key, v in targets.items()}
    for speaker in refs.keys() - {MODEL_SPEAKER}:
        ceilings[speaker] = fixed.get(speaker) or choose_ceiling([t[:4] for t in refs[speaker]], targets)
        keep_references(speaker)

    costs = np.array([st["align_cost"] for st in participants if not math.isnan(st["align_cost"])])
    med = np.median(costs) if len(costs) else math.nan
    mad = np.median(np.abs(costs - med)) if len(costs) else math.nan

    rows = []
    for st in participants:
        sites_heard = talker[st["sentence"]][st["heard"]][1]
        cost = st["align_cost"]
        # Far above the corpus's usual cost: restart, hesitation or a misplaced projection.
        st["check"] = bool(cost > med + 4 * 1.4826 * mad) if not math.isnan(cost) else ""
        ceiling = ceilings.get(st["participant"], CEILINGS[len(CEILINGS) // 2])
        for site_id in sorted(sites_heard.keys() & st["sites"].keys()):
            ss = st["sites"][site_id]
            r = {
                "participant": st["participant"],
                "sentence": st["sentence"],
                "heard": st["heard"],
                "other": st["other"],
                "site": site_id,
                "value_heard": sites_heard[site_id]["value"],
                "textgrid": st["textgrid"],
                "start": ss["start"],
                "end": ss["end"],
                "duration": ss["end"] - ss["start"],
                "ceiling": ceilings.get(st["participant"], ""),
                "align_cost": cost,
                "check_alignment": st["check"],
            }
            if is_reference(site_id):
                r["F1"], r["F2"] = st["rec"].vowel(ss, ceiling)
            rows.append(r)

    write_csv(
        out / "sites.csv",
        [
            "participant",
            "sentence",
            "heard",
            "other",
            "site",
            "value_heard",
            "textgrid",
            "start",
            "end",
            "duration",
            "align_cost",
            "check_alignment",
            "ceiling",
            "F1",
            "F2",
        ],
        rows,
    )
    flagged = sum(st["check"] is True for st in participants)
    return f"{len(participants)} participant files, {len(rows)} sites, {flagged} flagged check_alignment"


def write_csv(path, cols, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: round(v, 4) if isinstance(v, float) else v for c, v in ((c, r.get(c, "")) for c in cols)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", type=Path, nargs="?", default=Path("corpus"))
    ap.add_argument("-o", "--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    print(analyse(args.corpus, args.out))
    print(f"wrote {args.out}/sites.csv")


if __name__ == "__main__":
    main()
