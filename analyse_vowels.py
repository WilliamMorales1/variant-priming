"""All-vowel F1/F2 movement toward the heard model version, grouped by lexical phoneme.

usage: analyse_vowels.py MODEL_FORMANTS PART_FORMANTS PART_TG_DIR HEARD OUT_DIR
  MODEL_FORMANTS, PART_FORMANTS: f2/measure.py M4 CSVs (config n3_f2 is used)
  HEARD: model version the participant heard (v1 or v2)
"""

import csv
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth as pm
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parent
CONFIG = "n3_f2"
DRAWS = 20000
MIN_DUR = 0.05
# Model v1/v2 gap (z, F1-F2 plane) above which a token counts as differing between versions.
DIFF_Z = 0.5
VOWELS = ["ɛ̃", "œ̃", "ɔ̃", "ɑ̃", "i", "y", "u", "e", "ø", "o", "ɛ", "œ", "ɔ", "a", "ɑ", "ə"]
VOWEL_RE = re.compile("|".join(map(re.escape, VOWELS)))


def lexicon():
    rows = csv.DictReader((ROOT / "labeler" / "lexicon.tsv").open(), delimiter="\t")
    return {r["word"]: r for r in rows}


def lex_vowels(word, lex):
    """Lexical vowels of an MFA word; elided clitics (d', l') are looked up separately."""
    parts = re.split(r"(?<=')", word.lower().replace("’", "'"))
    ipa = "".join(lex[p]["ipa"] for p in parts if p)
    variable = max(int(lex[p]["lexical_variable"]) for p in parts if p)
    return VOWEL_RE.findall(ipa), variable


def mfa_vowels(tg_path):
    """Per word (in order): list of (phone, t0, t1) vowel intervals."""
    tg = pm.read(str(tg_path))
    names = [call(tg, "Get tier name", i) for i in range(1, call(tg, "Get number of tiers") + 1)]
    wt, pt = names.index("words") + 1, names.index("phones") + 1
    phones = [(call(tg, "Get start time of interval", pt, j), call(tg, "Get end time of interval", pt, j),
               call(tg, "Get label of interval", pt, j)) for j in range(1, call(tg, "Get number of intervals", pt) + 1)]
    out = []
    for i in range(1, call(tg, "Get number of intervals", wt) + 1):
        w = call(tg, "Get label of interval", wt, i)
        if not w:
            continue
        a, b = call(tg, "Get start time of interval", wt, i), call(tg, "Get end time of interval", wt, i)
        out.append((w, [(p, x, y) for x, y, p in phones if x >= a - 1e-4 and y <= b + 1e-4 and p in VOWELS]))
    return out


def label(tg_path, lex, mism):
    """Vowel tokens with phoneme_lexical; unmatched MFA vowels get NaN label and land in mism."""
    rows = []
    for wi, (w, vs) in enumerate(mfa_vowels(tg_path)):
        lv, var = lex_vowels(w, lex)
        mv = [p for p, _, _ in vs]
        lab = list(lv) if len(lv) == len(mv) else [None] * len(mv)
        if len(lv) != len(mv):
            for tag, i1, i2, j1, j2 in SequenceMatcher(a=lv, b=mv, autojunk=False).get_opcodes():
                if tag in ("equal", "replace") and i2 - i1 == j2 - j1:
                    lab[j1 : j2] = lv[i1:i2]
        if len(lv) != len(mv) or lv != mv:
            mism.append({"file": tg_path.stem, "word": w, "lexical": " ".join(lv), "mfa": " ".join(mv)})
        for vi, ((p, t0, t1), ph) in enumerate(zip(vs, lab)):
            rows.append({"word_idx": wi, "word": w, "vowel_idx": vi, "phone_mfa": p, "phoneme_lexical": ph,
                         "lexical_variable": var, "t0": t0, "t1": t1})
    return pd.DataFrame(rows)


def formants(path, folder=None):
    f = pd.read_csv(path)
    f = f[(f.config == CONFIG) & ((folder is None) | (f.file.str.split("/").str[0] == folder))].copy()
    f["stem"] = f.file.str.split("/").str[-1]
    return f.set_index(["stem", "t0"])[["F1", "F2"]]


def attach(tok, fm, stem):
    keys = [(stem, round(t, 4)) for t in tok.t0]
    fm = fm.copy()
    fm.index = pd.MultiIndex.from_arrays([fm.index.get_level_values(0), fm.index.get_level_values(1).round(4)])
    got = fm.reindex(keys)
    tok = tok.copy()
    tok["F1"], tok["F2"] = got.F1.to_numpy(), got.F2.to_numpy()
    return tok


def lobanov(df, ref):
    for k in ("F1", "F2"):
        df[f"z{k}"] = (df[k] - ref[k].mean()) / ref[k].std()
    return df


def signflip(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    obs = abs(x.mean())
    s = rng.choice([-1.0, 1.0], size=(DRAWS, len(x)))
    return float((np.abs((s * x).mean(axis=1)) >= obs - 1e-12).mean())


def summarise(df, col, rng, by="phoneme_lexical"):
    out = []
    groups = [(p, g) for p, g in df.groupby(by)] + [("pooled", df)]
    for p, g in groups:
        x = g[col].dropna()
        out.append({by: p, "measure": col, "n": len(x), "mean": x.mean(), "sites_gt0": int((x > 0).sum()),
                    "p": signflip(x, rng)})
    return out


def main():
    model_fm, part_fm, part_tg, heard, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
    out.mkdir(parents=True, exist_ok=True)
    lex, mism = lexicon(), []
    mfm, pfm = formants(model_fm, "model"), formants(part_fm)

    model, part = [], []
    for s in range(1, 6):
        sid = f"S0{s}"
        for v in ("v1", "v2"):
            t = attach(label(ROOT / "corpus" / "model" / f"{sid}_{v}.TextGrid", lex, mism), mfm, f"{sid}_{v}")
            model.append(t.assign(sentence=sid, version=v))
        for ph in ("before", "after"):
            t = attach(label(part_tg / f"{ph}_{sid}.TextGrid", lex, mism), pfm, f"{ph}_{sid}")
            part.append(t.assign(sentence=sid, phase=ph))
    model, part = pd.concat(model), pd.concat(part)
    # Model normalised on its own tokens (both versions); participant on `before` only so priming cannot move it.
    model = lobanov(model, model)
    part = lobanov(part, part[part.phase == "before"])

    key = ["sentence", "word_idx", "vowel_idx"]
    m = model.pivot_table(index=key, columns="version", values=["F1", "F2", "zF1", "zF2"])
    m.columns = [f"{a}_{b}" for a, b in m.columns]
    p = part.pivot_table(index=key, columns="phase", values=["F1", "F2", "zF1", "zF2", "t0", "t1"])
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    meta = part[part.phase == "before"].set_index(key)[["word", "phone_mfa", "phoneme_lexical", "lexical_variable"]]
    w = meta.join(p, how="inner").join(m, how="inner").reset_index()
    for ph in ("before", "after"):
        w[f"dur_{ph}"] = w[f"t1_{ph}"] - w[f"t0_{ph}"]
    w = w.drop(columns=[c for c in w.columns if c[:3] in ("t0_", "t1_")])

    for sp, lab in (("z", "z"), ("", "hz")):
        tgt = {k: w[f"{sp}{k}_{heard}"] for k in ("F1", "F2")}
        for k in ("F1", "F2"):
            w[f"move_{k}_{lab}"] = (w[f"{sp}{k}_before"] - tgt[k]).abs() - (w[f"{sp}{k}_after"] - tgt[k]).abs()
        d = {ph: np.hypot(w[f"{sp}F1_{ph}"] - tgt["F1"], w[f"{sp}F2_{ph}"] - tgt["F2"]) for ph in ("before", "after")}
        w[f"move_2d_{lab}"] = d["before"] - d["after"]
    other = "v1" if heard == "v2" else "v2"
    gv = np.stack([w[f"zF1_{heard}"] - w[f"zF1_{other}"], w[f"zF2_{heard}"] - w[f"zF2_{other}"]], 1)
    dv = np.stack([w["zF1_after"] - w["zF1_before"], w["zF2_after"] - w["zF2_before"]], 1)
    w["model_gap_z"] = np.linalg.norm(gv, axis=1)
    # Sign follows the heard version, so > 0 = toward heard for either group.
    w["proj_v1v2"] = (dv * gv).sum(1) / np.where(w.model_gap_z > 0, w.model_gap_z, np.nan)
    w["heard"] = heard
    w.to_csv(out / "vowels.csv", index=False, float_format="%.4f")
    pd.DataFrame(mism).drop_duplicates().to_csv(out / "lexicon_mismatch.csv", index=False)

    rng = np.random.default_rng(0)
    ok = w[(w.dur_before >= MIN_DUR) & (w.dur_after >= MIN_DUR)]
    rows = []
    for subset, df in (("all", w), ("dur>=50ms", ok), ("lexical_fixed", w[w.lexical_variable == 0])):
        for col in ("move_F1_z", "move_F2_z", "move_2d_z", "move_F1_hz", "move_F2_hz", "move_2d_hz"):
            rows += [dict(r, subset=subset) for r in summarise(df, col, rng)]
    diff = w[w.model_gap_z >= DIFF_Z]
    rows += [dict(r, subset=f"model_gap>={DIFF_Z}z") for r in summarise(diff, "proj_v1v2", rng)]
    rows += [dict(r, subset=f"model_gap>={DIFF_Z}z") for r in summarise(diff, "move_2d_z", rng)]
    summ = pd.DataFrame(rows)[["subset", "measure", "phoneme_lexical", "n", "mean", "sites_gt0", "p"]]
    summ.to_csv(out / "vowel_summary.csv", index=False, float_format="%.4f")
    print(len(w), "tokens;", len(mism), "mismatch rows")
    print(summ[(summ.phoneme_lexical == "pooled")].to_string(index=False))


if __name__ == "__main__":
    main()
