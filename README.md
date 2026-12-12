# variant-priming

![Tests](https://github.com/WilliamMorales1/variant-priming/actions/workflows/tests.yml/badge.svg)

Does hearing one version of a sentence move a listener's vowels toward it? Participants read sentences before and after hearing one of two recordings by a model talker. The two versions differ in phonetic variables, such as French F1/F2 of vowels or optional liaison. `analyse_vowels.py` measures F1 and F2 of every vowel token, labels each with its phoneme from a hand-made IPA transcript of the model talker (`stimuli/sentences.txt`), and tests whether the token moves toward the heard model token after hearing it, per phoneme and pooled. No claim is made about which phoneme category a produced vowel belongs to. Liaison is scored by an automatic detector (`liaison/detect_w2v.py`): a wav2vec2 phone recogniser checks whether the liaison consonant is decoded at the junction. Forced alignment (`liaison/detect_mfa.py`) gives the junction windows and a cross-check.

Any language works if an MFA acoustic model exists. `stimuli/sentences.txt` holds, per sentence, the orthographic line, then the model talker's IPA in `[ ]`; `‿` marks a liaison junction, the phone before it is the liaison consonant (v2 realises it, v1 does not). Sample French recordings, transcripts, and word-aligned TextGrids live in `corpus/source/`. Formant method choice (band-limited model audio): `results/f2_methods/SUMMARY.md`..

## Dependencies

Python 3.10+ with numpy, pandas, praat-parselmouth (formants, TextGrids), PyTorch 2.6+ and transformers (Colab scripts in `f2/colab`, `liaison/colab`). Dev: pytest, ruff. Forced alignment uses [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) 3.4.3 (Docker image `mmcauliffe/montreal-forced-aligner:v3.4.3`). Listed in `pyproject.toml`, locked in `uv.lock`.

## Quick start

```fish
uv sync && source .venv/bin/activate.fish   # bash/zsh: source .venv/bin/activate
python analyse_priming.py corpus -o results                    # MFCC DTW projection of R and L sites
python analyse_vowels.py MODEL_FM PART_FM PART_TG v2 results/vowels   # all-vowel F1/F2 movement
```

`MODEL_FM` and `PART_FM` are formant CSVs from `f2/measure.py` (AudioSR + FastTrack-style tracking, see `results/f2_methods/SUMMARY.md`). `PART_TG` is the participant's MFA TextGrid folder.

1. Record the model talker's two versions of each sentence, transcribe them in `stimuli/sentences.txt`, and add R/L sites with `python stimuli/make_sites.py corpus/model`.
2. Record each participant repeating the version they heard, and run the script. It writes each participant's projected sites to `participants/<name>.auto.TextGrid`.
3. Check the projections in Praat, fixing interval boundaries.
4. Rerun. Read `results/vowels/vowel_summary.csv` for per-phoneme tests and `results/vowels/vowels.csv` for every token.

A run peaks at about 2 GB of RAM and runs on a laptop CPU.

## License

MIT
