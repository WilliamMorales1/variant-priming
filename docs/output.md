# Output

Priming = participant F1/F2 moving toward the heard model token, after vs before hearing it. No output assigns a produced vowel to a phoneme category.

## `analyse_vowels.py`: all-vowel movement

Every vowel token in the participant's MFA alignment, labeled with its lexical phoneme from French Wiktionary (`labeler/lexicon.tsv`, first listed pronunciation). Formants for model and participant come from `f2/measure.py` (AudioSR bandwidth extension, then FastTrack-style Burg, 3 formants, config `n3_f2`; choice in `results/f2_methods/SUMMARY.md`). Participant z = Lobanov with centre and spread from `before` tokens only, applied to `before` and `after`, so priming cannot move the normalization. Model talker z = Lobanov over its own v1 + v2 tokens.

### `vowels.csv`

One row per vowel token (sentence, word, vowel position).

| column | meaning |
|---|---|
| `phoneme_lexical` | lexical vowel from Wiktionary |
| `phone_mfa` | MFA phone, diagnostics only |
| `lexical_variable` | 1 = word has two or more Wiktionary pronunciations |
| `F1_before`, `F2_before`, `F1_after`, `F2_after` | participant Hz; `zF1_*`, `zF2_*` = z |
| `F1_v1` … `zF2_v2` | model talker, both versions |
| `dur_before`, `dur_after` | MFA interval (s); below 50 ms formants are unreliable |
| `move_F1_z`, `move_F2_z`, `move_2d_z` | `|P_before − T_heard| − |P_after − T_heard|`; > 0 = toward heard token. 2D = Euclidean in F1/F2 |
| `move_*_hz` | same in Hz (robustness check) |
| `model_gap_z` | distance between model v1 and v2 tokens (z, F1/F2 plane) |
| `proj_v1v2` | projection of `P_after − P_before` on unit vector from other to heard model token; > 0 = toward heard. Used only where `model_gap_z` ≥ 0.5 |

### `vowel_summary.csv`

Per `subset` (`all`, `dur>=50ms`, `lexical_fixed`, `model_gap>=0.5z`), `measure` and `phoneme_lexical` (plus `pooled`): `n`, `mean`, `sites_gt0` (tokens > 0), `p` (sign-flip permutation, two-sided, 20000 draws).

### `lexicon_mismatch.csv`

Words where the lexical vowel sequence differs from MFA's phones (e.g. `un` œ̃ vs ɛ̃). Unequal counts are aligned by sequence matching; unmatched tokens get no label.

## Liaison: `liaison/`

`liaison/detect_mfa.py` (D1) realigns each junction with MFA using two pronunciations, with and without the liaison consonant, and keeps the better one. `liaison/colab/w2v_logits.py` (Colab GPU) saves wav2vec2 espeak phone posteriors; `liaison/detect_w2v.py` (D2) decodes the window from the midpoint of word 1's last vowel to the midpoint of word 2's first vowel. D2 is most accurate on the model talker (24/28 vs D1 18/28) and gives `liaison_detected`. `liaison/summarise.py D1_CSV D2_CSV SITES_CSV OUT_DIR` writes `results/liaison_detector/SUMMARY.md` (accuracy on the model talker, participant before/after counts, exact sign-flip p) and `participant_liaison.csv`:

| column | meaning |
|---|---|
| `d1_detected` | 1 = MFA chose the pronunciation with the liaison consonant |
| `d4_dtw` | MFCC DTW cost to model v1 minus cost to v2 at the junction; > 0 = nearer v2 (liaison) |
| `d4_detected` | `d4_dtw` > 0 |
| `d2_post` | max posterior of the liaison consonant in the junction window |
| `d2_detected` | 1 = greedy CTC path in the window contains the consonant (/t/ also `ts`) |
| `d2_path` | greedy CTC phones in the window |
| `liaison_detected` | `+` / `-` from D2 |

## `analyse_priming.py`: site projection and contrast position

### Placing a vowel site

Each participant `V` site is placed along the model talker's contrast direction for its vowel pair. The direction is the model talker's mean A − B difference, averaged over all sites with the same vowel pair. The position is measured from the site's model talker midpoint in units of the pooled contrast size: 0 = other-version token, 1 = heard-version token. Position is continuous; it is not turned into a category.

- `--metric vector` (default): layer 24 of WavLM-large, frames unit-normalized and mean-pooled over the site (after Choi et al. 2026).
- `--metric formant`: F1/F2 (Praat Burg, central 50% of the vowel), Lobanov-normalized from `R` tokens.

### `results/sites.csv`

One row per participant × vowel site.

| column | meaning |
|---|---|
| `start`, `end`, `duration` | site interval in the participant file (s) |
| `textgrid` | `auto` (projected) or `manual` (hand-corrected boundaries) |
| `align_cost`, `check_alignment` | mean DTW cost; flagged when above the corpus median + 4 scaled MAD (restart, hesitation, bad projection) |
| `ceiling` | formant ceiling used for that speaker |
| `F1`, `F2`, `F1_heard`, … `F2_other` | Hz, participant and both model versions |
| `z1`, `z2` | participant Lobanov z-scores |
| `position`, `formant_position`, `vector_position` | 0 = other-version token, 1 = heard-version token (`vector_*` empty with `--metric formant`) |
| `formant_off_axis` | distance from the contrast line (same units) |

### `results/model.txt`

Within-participant permutation test (10,000 shuffles of the heard version inside each participant) on `position`, oriented toward each site's alphabetically first version, plus each participant's difference. Needs participants who heard both versions.

## Limits

- Listen to files flagged `check_alignment`.
- One participant so far: no mixed model. Tests are permutation only.
- D2 is right on 24/28 model talker junctions (D1 18/28); participant liaison counts are detector output.
