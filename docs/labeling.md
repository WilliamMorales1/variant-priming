# Labeling, lexicon and mid-vowel charts

Tools for labeling the model talker's sentence pairs, building the lexicon and checking the vowel contrast. `lexicon.tsv` feeds `analyse_vowels.py`; `labels_model.csv` feeds `make_sites.py` (L values).

```
labeler/
  denoise.sh          # writes <dir>_denoised/ next to a corpus dir, originals untouched
  serve.py            # local labeling server
  index.html          # labeling page
  labels_model.csv    # saved labels for corpus/model (git-ignored, created on first run)
  fetch_lexicon.py    # Wiktionary IPA -> lexicon.tsv
  lexicon.tsv         # word, IPA, variants, source
  make_sites.py       # R and L sites tier for model TextGrids
plots/
  mid_vowel_chart.py  # F1/F2 charts of the mid vowels
```

## Denoising

```fish
labeler/denoise.sh corpus/model corpus/model_alt
```

Each `.wav` gets a 60 Hz high-pass and ffmpeg `afftdn` (12 dB reduction, adaptive noise tracking), at 16 kHz mono. `.lab` and `.TextGrid` files are copied, so the denoised directory is a drop-in copy with identical timing. The recordings were already quiet; the noise floor drops by 3 to 9 dB and speech level is unchanged.

## Labeling page

```fish
python labeler/serve.py corpus/model [port]    # default port 8000
```

Open `http://localhost:8000`. One page per sentence, with a card for each version (`v1`, `v2`): play button, transcript, and `+` / `-` buttons for `liaison`. Each click autosaves to `labeler/labels_<dir>.csv`, and reopening resumes at the first incomplete pair. The checkbox switches between denoised and original audio when `<dir>_denoised` exists.

Keys: `1` / `2` play v1 / v2; `L` and `Shift+L` set liaison `+` / `-` (act on the last version played); arrows change pair.

Columns: `file,sentence,version,text,liaison`. Unlabeled cells stay empty.

`liaison` describes the model stimulus, set by listening to the model talker. Participant liaison comes from the automatic detector (`liaison/detect_w2v.py`), not from this page.

## Lexical vowel labels

No listener labels vowels. Each vowel token takes its lexical phoneme from French Wiktionary.

```fish
python labeler/fetch_lexicon.py corpus/model corpus/model_alt
```

Reads every word in the `.lab` files (elided clitics such as `d'`, `l'` split off) and writes `labeler/lexicon.tsv`: `word, ipa, ipa_all, lexical_variable, source`. `ipa` is the first pronunciation listed; `ipa_all` keeps all of them; `lexical_variable = 1` when there are two or more. Rows with `source=manual` are hand-filled and kept on refetch. Current file: 71 words, 0 missing, 13 `lexical_variable`, 1 manual (`as`).

`analyse_vowels.py` aligns each word's lexical vowels with its MFA vowel intervals. Each token gets `phoneme_lexical` (label) and `phone_mfa` (diagnostic). Differences go to `results/<run>/vowels/lexicon_mismatch.csv`.

`labeler/make_sites.py` adds only `R` (reference vowel) and `L` (liaison) sites to the model TextGrids.

## Mid-vowel charts

```fish
python plots/mid_vowel_chart.py [--final-only] [-o out.png]
```

One panel for v1 and one for v2. Needs matplotlib in the environment (`conda install -n variant-priming matplotlib`). Axes are reversed like a vowel quadrilateral (F2 on x, F1 on y). Each token is drawn as its IPA symbol, with a 1.5 sd ellipse per vowel (hidden under 4 tokens) and a filled marker at the mean. Tokens are vowels of 60 ms or more, F1/F2 taken as the median over the central half of the vowel and three formant ceilings (5000, 5500, 6000 Hz).

| option | effect |
|---|---|
| `--final-only` | drop vowels followed by another vowel in the same word (nonfinal syllables) |
| `--audio`, `-o` | override the audio directory and output path |

Output goes to `plots/` (git-ignored). Only the vertical axis (F1) is reliable here: model audio rolls off at about 3 kHz (-33 dB at 3000 Hz), so fixed-ceiling Burg F2 spreads implausibly (e.g. /e/ from 500 to 2200 Hz). The analysis pipeline recovers F2 with AudioSR bandwidth extension then multi-ceiling tracking (synthetic median |dF2| 18 Hz; `results/f2_methods/SUMMARY.md`).
