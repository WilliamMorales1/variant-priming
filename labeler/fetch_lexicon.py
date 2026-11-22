"""Fetches French Wiktionary IPA for every word in the corpus .lab files into labeler/lexicon.tsv.

usage: fetch_lexicon.py LAB_DIR ...   (keeps rows with source=manual)
"""

import csv
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).parent / "lexicon.tsv"
RAW = "https://fr.wiktionary.org/w/index.php?action=raw&title="
PAGE = "https://fr.wiktionary.org/wiki/"
# Headword lines list variants in order; section lines with a region prefix are skipped.
HEAD = re.compile(r"^'''[^']+'''\s*\{\{pron\|([^}]*?)\|fr\}\}", re.MULTILINE)
SECT = re.compile(r"^\*\s*\{\{pron\|([^}]*?)\|fr\}\}", re.MULTILINE)


def words(dirs):
    out = set()
    for d in dirs:
        for f in Path(d).glob("*.lab"):
            out |= set(re.findall(r"[\wœæ’']+", f.read_text().lower().replace("’", "'")))
    # MFA splits elisions; keep both clitic and host.
    return sorted({p for w in out for p in re.split(r"(?<=')", w) if p})


def fetch(word):
    url = PAGE + urllib.parse.quote(word)
    req = urllib.request.Request(RAW + urllib.parse.quote(word.replace("'", "’")), headers={"User-Agent": "variant-priming-lexicon/0.1 (research script)"})
    try:
        text = urllib.request.urlopen(req, timeout=20).read().decode()
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        return [], url
    fr = text.split("== {{langue|fr}} ==", 1)
    if len(fr) < 2:
        return [], url
    sec = re.split(r"\n== \{\{langue\|", fr[1], maxsplit=1)[0]
    found = HEAD.findall(sec) or SECT.findall(sec)
    prons = list(dict.fromkeys(v.strip().replace("ˈ", "") for f in found for v in f.split("|")
                               if v.strip() and "=" not in v))
    # Other entries on the page (abbreviations, locutions) add multi-word or longer forms.
    prons = [v for v in prons if " " not in v and v.count(".") <= prons[0].count(".") + 1] if prons else []
    return prons, url


if __name__ == "__main__":
    old = {}
    if OUT.exists():
        old = {r["word"]: r for r in csv.DictReader(OUT.open(), delimiter="\t")}
    rows = []
    for w in words(sys.argv[1:]):
        if old.get(w, {}).get("source") == "manual":
            rows.append(old[w])
            continue
        prons, url = fetch(w)
        rows.append({"word": w, "ipa": prons[0] if prons else "", "ipa_all": " | ".join(prons),
                     "lexical_variable": int(len(prons) > 1), "source": url if prons else "missing"})
        time.sleep(1.0)
    with OUT.open("w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]), delimiter="\t")
        wr.writeheader()
        wr.writerows(rows)
    print(len(rows), "words;", sum(r["source"] == "missing" for r in rows), "missing")
