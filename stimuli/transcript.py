"""Model talker transcript: per-word vowels and liaison junctions from stimuli/sentences.txt.

sentences.txt holds, per sentence (S01, S02, ... in file order), an orthographic line, then the IPA line in [ ].
IPA words are split on spaces and ‿; ‿ marks a liaison junction and the phone before it is the liaison consonant.
The same line describes v1 and v2: v2 realises every liaison consonant, v1 none.
"""

import re
from dataclasses import dataclass
from pathlib import Path

PATH = Path(__file__).resolve().parent / "sentences.txt"
VOWELS = ["ɛ̃", "œ̃", "ɔ̃", "ɑ̃", "i", "y", "u", "e", "ø", "o", "ɛ", "œ", "ɔ", "a", "ɑ", "ə"]
VOWEL_RE = re.compile("|".join(map(re.escape, VOWELS)))
LIAISON_CONSONANTS = set("ztnpʁk")


@dataclass
class Word:
    ortho: str
    ipa: str
    vowels: list
    liaison: str | None  # consonant if a liaison junction follows this word


def norm(word):
    return word.lower().replace("’", "'")


def ortho_words(line):
    return [norm(w) for w in re.split(r"[\s‿]+", re.sub(r"[.,;:!?]", " ", line)) if w]


def parse_ipa(line):
    out = []
    for chunk in line.strip().strip("[]").split():
        parts = chunk.split("‿")
        for i, p in enumerate(parts):
            cons = None
            if i < len(parts) - 1:
                cons = p[-1]
                if cons not in LIAISON_CONSONANTS:
                    raise ValueError(f"no liaison consonant before ‿ in {chunk!r}")
            out.append((p, cons))
    return out


def load(path=PATH):
    """load returns {sentence id: [Word, ...]} with orthographic and IPA words paired by position."""
    lines = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]
    if len(lines) % 2:
        raise ValueError(f"{path}: odd number of lines")
    out = {}
    for k in range(0, len(lines), 2):
        sid = f"S{k // 2 + 1:02d}"
        orth, ipa = ortho_words(lines[k]), parse_ipa(lines[k + 1])
        if len(orth) != len(ipa):
            raise ValueError(f"{sid}: {len(orth)} orthographic words, {len(ipa)} IPA words")
        out[sid] = [Word(o, i, VOWEL_RE.findall(i), c) for o, (i, c) in zip(orth, ipa)]
    return out


def junctions(sentences=None):
    """junctions returns {sentence id: [(word index, word 1, word 2, consonant), ...]}."""
    sentences = sentences or load()
    return {
        sid: [(k, w.ortho, ws[k + 1].ortho, w.liaison) for k, w in enumerate(ws) if w.liaison]
        for sid, ws in sentences.items()
    }


if __name__ == "__main__":
    js = junctions()
    for sid, ws in load().items():
        print(sid, " ".join(f"{w.ortho}[{''.join(w.vowels)}]" for w in ws))
        print("   ", ", ".join(f"{a}_{b}:{c}" for _, a, b, c in js[sid]))
    print(sum(map(len, js.values())), "junctions")
