# variant-priming

![Tests](https://github.com/WilliamMorales1/variant-priming/actions/workflows/tests.yml/badge.svg)

Does hearing one version of a sentence move a listener's vowels toward it? Participants read sentences before and after hearing one of two recordings by a model talker. The two versions differ in phonetic variables, such as French nonfinal mid vowels or optional liaison. `analyse_vowels.py` measures F1 and F2 of every vowel token, labels each with its lexical phoneme from French Wiktionary (`labeler/lexicon.tsv`), and tests whether the token moves toward the heard model token after hearing it, per phoneme and pooled. No claim is made about which phoneme category a produced vowel belongs to. Liaison is scored by an automatic detector (`liaison/detect_w2v.py`): a wav2vec2 phone recogniser checks whether the liaison consonant is decoded at the junction. Forced alignment (`liaison/detect_mfa.py`) gives the junction windows and a cross-check.

Any language works if a pronunciation lexicon and an MFA acoustic model exist. Sample French recordings, transcripts, and word-aligned TextGrids live in `corpus/source/`. Formant method choice (band-limited model audio): `results/f2_methods/SUMMARY.md`. See [`method.pdf`](method.pdf) for equations and method limitations.

## Dependencies

Python 3.10+ with numpy, pandas, praat-parselmouth (formants, TextGrids), PyTorch 2.6+ and transformers (Colab scripts in `f2/colab`, `liaison/colab`). Dev: pytest, ruff. Pinned in `environment.yml` (conda) and `pyproject.toml` (pip); see [Setup](docs/setup.md). [Praat](https://www.fon.hum.uva.nl/praat/) is needed for annotation and `review_sites.praat`.

## Quick start

```fish
conda env create -f environment.yml
conda activate variant-priming
python analyse_priming.py corpus -o results                    # MFCC DTW projection of R and L sites
python analyse_vowels.py MODEL_FM PART_FM PART_TG v2 results/vowels   # all-vowel F1/F2 movement
python plots/vowel_chart.py results/vowels --tokens               # mean per phoneme: model, before, after
python plots/movement_chart.py results/vowels                   # per-token arrows relative to heard model token
```

`MODEL_FM` and `PART_FM` are formant CSVs from `f2/measure.py` (AudioSR + FastTrack-style tracking, see `results/f2_methods/SUMMARY.md`). `PART_TG` is the participant's MFA TextGrid folder.

1. Record the model talker's two versions of each sentence and mark the sites in Praat ([annotation](docs/annotation.md)).
2. Record each participant repeating the version they heard, and run the script. It writes each participant's projected sites to `participants/<name>.auto.TextGrid`.
3. Check the projections with `review_sites.praat`, fixing interval boundaries ([review](docs/annotation.md#reviewing-participant-files)).
4. Rerun. Read `results/vowels/vowel_summary.csv` for per-phoneme tests and `results/vowels/vowels.csv` for every token ([output](docs/output.md)).

A run peaks at about 2 GB of RAM and runs on a laptop CPU.

## Docs

- [Setup](docs/setup.md): conda, pip, CPU-only PyTorch, tests.
- [Annotation](docs/annotation.md): corpus layout, model-talker TextGrids, formant ceilings, reviewing participant files.
- [Output](docs/output.md): `vowels.csv`, `vowel_summary.csv`, liaison and `sites.csv` columns, limits.
- [Labeling](docs/labeling.md): denoising, the Wiktionary lexicon, the model liaison label page.
- [Validation](docs/validation.md): results on the synthetic TTS corpus and how to rebuild it.

## License

MIT
