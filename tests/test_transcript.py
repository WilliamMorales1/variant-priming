import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stimuli"))
import transcript


def test_corpus_junctions():
    js = transcript.junctions()
    assert sum(map(len, js.values())) == 13
    assert js["S01"][0] == (0, "pendant", "une", "t")
    assert all(b != "aller" for j in js.values() for _, _, b, _ in j)


def test_parse(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("Après un jeûne, d’énergie.\n[apʁɛz‿ɛ̃ ʒøn denɛʁʒi]\n")
    ws = transcript.load(p)["S01"]
    assert [w.ortho for w in ws] == ["après", "un", "jeûne", "d'énergie"]
    assert [w.vowels for w in ws] == [["a", "ɛ"], ["ɛ̃"], ["ø"], ["e", "ɛ", "i"]]
    assert [w.liaison for w in ws] == ["z", None, None, None]


def test_word_count_mismatch(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("Un deux trois\n[ɛ̃ dø]\n")
    with pytest.raises(ValueError):
        transcript.load(p)


def test_liaison_needs_consonant(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("Sont excellents\n[sɔ̃‿ɛksɛlɑ̃]\n")
    with pytest.raises(ValueError):
        transcript.load(p)
