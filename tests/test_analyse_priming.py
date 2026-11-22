import math

import numpy as np
import pandas as pd
import parselmouth
import pytest
from parselmouth.praat import call

import analyse_priming as ap

RATE = 16000
# Male-ish targets (F1, F2) in Hz; participants get a longer vocal tract via a scale factor.
VOWELS = {"a": (750, 1300), "i": (300, 2300), "u": (320, 800), "e": (400, 2000), "E": (580, 1750)}


def vowel(label, scale=1.0, f0=120, dur=0.16):
    f1, f2 = (f * scale for f in VOWELS[label])
    k = call("Create KlattGrid from vowel", label, dur, f0, f1, 80, f2, 90, 2600 * scale, 120, 3500 * scale, 0.05, 1000)
    return call(call(k, "To Sound"), "Resample", RATE, 50).values[0]


def utterance(labels, scale=1.0, f0=120):
    """utterance concatenates vowels between quiet gaps and returns the sound and each vowel's interval."""
    rng = np.random.default_rng(0)
    gap = 1e-4 * rng.standard_normal(int(0.05 * RATE))
    parts, spans, t = [1e-4 * rng.standard_normal(int(0.2 * RATE))], [], 0.2
    for lab in labels:
        v = vowel(lab, scale, f0)
        spans.append((t, t + len(v) / RATE))
        parts += [v, gap]
        t += (len(v) + len(gap)) / RATE
    parts.append(1e-4 * rng.standard_normal(int(0.2 * RATE)))
    return parselmouth.Sound(np.concatenate(parts), RATE), spans


# Sentence: (site ids, version A vowels, version B vowels); unlabelled vowels differ between versions.
SENTENCES = {
    "S01": (["R1", "", "R2"], ["a", "e", "i"], ["a", "E", "i"]),
    "S02": (["R1", "", "R2", "R3"], ["i", "E", "a", "u"], ["i", "e", "a", "u"]),
}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    (root / "model").mkdir()
    (root / "participants").mkdir()
    for sentence, (ids, va, vb) in SENTENCES.items():
        for version, labels in (("A", va), ("B", vb)):
            snd, spans = utterance(labels)
            snd.save(str(root / "model" / f"{sentence}_{version}.wav"), "WAV")
            sites = {k: {"value": lab, "start": s, "end": e} for k, lab, (s, e) in zip(ids, labels, spans) if k}
            ap.write_sites(root / "model" / f"{sentence}_{version}.TextGrid", snd.duration, sites)
            # P01 imitates the version heard; P02 always says [e].
            snd, _ = utterance(labels, scale=1.12, f0=200)
            snd.save(str(root / "participants" / f"P01_{sentence}_{version}.wav"), "WAV")
            fixed = [lab if k else "e" for k, lab in zip(ids, labels)]
            snd, _ = utterance(fixed, scale=1.08, f0=180)
            snd.save(str(root / "participants" / f"P02_{sentence}_{version}.wav"), "WAV")
    return root


def test_end_to_end_projection(corpus, tmp_path):
    ap.analyse(corpus, tmp_path)
    rows = pd.read_csv(tmp_path / "sites.csv")
    assert len(rows) == 2 * 2 * (2 + 3)  # participants x heard versions x R sites (S01 + S02)
    assert (rows["duration"] > 0.1).all()
    assert not {"position", "value_estimated", "matches_heard", "value_coded"} & set(rows.columns)
    # Projected R vowels keep their quality: F2 of [i] above F2 of [a].
    by = rows.groupby("value_heard").F2.median()
    assert by["i"] > by["a"] + 500
    assert (corpus / "participants" / "P01_S01_A.auto.TextGrid").exists()


def test_manual_textgrid_overrides_projection(corpus, tmp_path):
    auto = corpus / "participants" / "P02_S01_A.auto.TextGrid"
    manual = corpus / "participants" / "P02_S01_A.TextGrid"
    sites = ap.read_sites(auto)
    ap.write_sites(manual, parselmouth.Sound(str(auto.with_suffix("").with_suffix(".wav"))).duration, sites)
    try:
        ap.analyse(corpus, tmp_path)
    finally:
        manual.unlink()
    row = pd.read_csv(tmp_path / "sites.csv").query("participant == 'P02' and sentence == 'S01' and heard == 'A'")
    assert (row.textgrid == "manual").all()


def test_sites_round_trip(tmp_path):
    sites = {"R1": {"value": "a", "start": 0.1, "end": 0.2}, "L1": {"value": "z", "start": 0.2, "end": 0.3}}
    ap.write_sites(tmp_path / "x.TextGrid", 1.0, sites)
    back = ap.read_sites(tmp_path / "x.TextGrid")
    assert back.keys() == sites.keys()
    for k, s in sites.items():
        assert back[k]["value"] == s["value"]
        assert back[k]["start"] == pytest.approx(s["start"])
        assert back[k]["end"] == pytest.approx(s["end"])


def test_dtw_identical_sequences_follow_diagonal():
    x = np.random.default_rng(1).standard_normal((30, 4))
    path, cost = ap.dtw_path(x, x)
    assert cost == pytest.approx(0.0)
    assert (path[:, 0] == path[:, 1]).all()


def test_dtw_stretched_sequence_maps_frames_to_their_copies():
    x = np.random.default_rng(2).standard_normal((20, 4))
    y = np.repeat(x, 2, axis=0)
    path, _ = ap.dtw_path(x, y)
    assert tuple(path[0]) == (0, 0) and tuple(path[-1]) == (19, 39)
    assert all(j // 2 == i for i, j in path)


def test_speech_frames_drops_long_pauses_only():
    times = np.arange(0, 2.0, 0.01)
    level = np.full_like(times, 20.0)
    for lo, hi in ((0.2, 0.6), (0.7, 0.9), (1.4, 1.8)):  # 100 ms pause, then 500 ms pause
        level[(times >= lo) & (times < hi)] = 80.0
    kept = times[ap.speech_frames(times, level)]
    assert kept.min() == pytest.approx(0.2 - ap.EDGE, abs=0.011)
    assert kept.max() == pytest.approx(1.79 + ap.EDGE, abs=0.011)
    assert np.any(np.isclose(kept, 0.65))  # short pause kept
    assert not np.any(np.isclose(kept, 1.15))  # long pause interior dropped
    assert np.any(np.isclose(kept, 0.92))  # margin after speech kept


def test_plausible_reference():
    assert ap.plausible_reference("i", 300, 2300)
    assert not ap.plausible_reference("i", 800, 2300)
    assert not ap.plausible_reference("a", math.nan, 1300)
    assert ap.plausible_reference("o", 450, 900)  # no range for unknown labels


class FakeRecording:
    """FakeRecording returns formants that agree across tokens only at the true ceiling."""

    def __init__(self, f, true_ceiling, jitter):
        self.f, self.true, self.jitter = f, true_ceiling, jitter

    def vowel(self, _site, ceiling):
        err = 1 + self.jitter * (ceiling - self.true) / 1000
        return self.f[0] * err, self.f[1] * err


def test_choose_ceiling_finds_consistent_setting():
    refs = [(FakeRecording((750, 1300), 5000, j), None, "a", ("S", "R1")) for j in (-0.3, 0.0, 0.3)]
    refs += [(FakeRecording((300, 2300), 5000, j), None, "i", ("S", "R2")) for j in (-0.2, 0.2)]
    assert ap.choose_ceiling(refs) == 5000
