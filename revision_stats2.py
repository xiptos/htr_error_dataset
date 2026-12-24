"""Second round of revision analyses (Reviewer 2, detailed comments).

Reads results/predictions_scored.csv, the isolated-glyph predictions
(results/predictions_glyphs/) and dataset/metadata.csv, and writes to
results/revision/:

  repair_confusability.csv   R2.4: could each repair be visual confusion? For
                             every VLM, its repairs split by how the SAME model
                             reads the inserted glyph on its own: as the
                             original letter (visual confusion can explain the
                             repair), as the inserted letter (it cannot), or as
                             something else.
  covariates_gee.csv         R2.4/R2.5: logistic GEE over the seven VLMs,
                             clustered by writer, of faithful reading and of
                             repair on minimal pair, original- and corrupted-word
                             frequency, word length, position of the altered
                             letter and glyph confusability.
  repair_by_frequency.csv    repair and faithful rate by frequency tercile of the
                             original word, per VLM.
  strict_scoring.csv         minor comment: rates under strict scoring (raw
                             output, case- and punctuation-sensitive) next to
                             the normalised scoring used in the paper.

Confusability of an item is the share of OTHER instruction-following VLMs
that read its inserted glyph, shown alone, as the original letter, so a
model's own reading never enters its covariate.

    python revision_stats2.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from revision_stats import DEFAULT, holm, load, name, wilson  # noqa: E402
from systems import SYSTEMS_BY_NAME  # noqa: E402
from textmetrics import normalize_prediction  # noqa: E402

OUT = Path("results/revision")
GLYPH_DIR = Path("results/predictions_glyphs")
VLMS = ["glm_4_6v", "glm_4_6v_flash", "qwen3_vl_8b", "olmocr_2_7b", "qwen3_vl_30b_a3b",
        "qwen3_vl_2b", "lightonocr_1b"]
INSTRUCT = [s for s in VLMS if s != "lightonocr_1b"]  # read isolated glyphs reliably


def glyph_readings() -> pd.DataFrame:
    """id x system: how the system reads the inserted glyph alone ('new' / 'orig' / 'other')."""
    meta = pd.read_csv("dataset/metadata.csv", dtype={"id": str}).set_index("id")
    cols = {}
    for s in VLMS:
        g = pd.read_csv(GLYPH_DIR / f"{s}.csv", dtype={"id": str}, keep_default_na=False)
        g = g[g.condition == "glyph_new"].set_index("id")
        r = pd.Series([normalize_prediction(x, SYSTEMS_BY_NAME[s].cleanup) for x in g.prediction], index=g.index)
        new = meta.loc[r.index, "new_letter"].str.lower()
        orig = meta.loc[r.index, "original_letter"].str.lower()
        cols[s] = np.where(r == new, "new", np.where(r == orig, "orig", "other"))
        cols[s] = pd.Series(cols[s], index=r.index)
    return pd.DataFrame(cols)


def repair_confusability(preds: pd.DataFrame, gl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in VLMS:
        e = preds[(preds.system == s) & (preds.variant == DEFAULT) & (preds.condition == "error")].set_index("id")
        d = e.join(gl[s].rename("glyph"), how="inner")
        rep = d[d.repaired_to_original]
        n = len(rep)
        r = {"system": s, "display_name": name(s), "n_items": len(d), "n_repairs": n}
        for k in ("orig", "new", "other"):
            m = int((rep.glyph == k).sum())
            r[f"repairs_glyph_read_as_{k}"] = m / n if n else np.nan
            r[f"repairs_glyph_read_as_{k}_lo"], r[f"repairs_glyph_read_as_{k}_hi"] = wilson(m, n)
        # repair rate conditional on how the glyph alone is read
        for k in ("orig", "new", "other"):
            x = d[d.glyph == k]
            r[f"repair_rate_if_glyph_{k}"] = x.repaired_to_original.mean() if len(x) else np.nan
            r[f"n_glyph_{k}"] = len(x)
        rows.append(r)
    return pd.DataFrame(rows)


def brown_counts() -> Counter:
    import nltk
    from nltk.corpus import brown
    nltk.download("brown", quiet=True)
    return Counter(w.lower() for w in brown.words())


def covariates(preds: pd.DataFrame, gl: pd.DataFrame, counts: Counter) -> pd.DataFrame:
    meta = pd.read_csv("dataset/metadata.csv", dtype={"id": str}).set_index("id")
    item = pd.DataFrame(index=meta.index)
    item["log_freq_original"] = np.log10(1 + meta.word.str.lower().map(counts).fillna(0))
    item["log_freq_corrupted"] = np.log10(1 + meta.error_word.str.lower().map(counts).fillna(0))
    item["word_length"] = meta.word.str.len()
    li, ln = meta.letter_index.astype(int), meta.word.str.len()
    item["pos_first"] = (li == 0).astype(int)
    item["pos_last"] = (li == ln - 1).astype(int)
    conf_all = (gl[INSTRUCT] == "orig")
    rows, frames = [], []
    for s in VLMS:
        e = preds[(preds.system == s) & (preds.variant == DEFAULT) & (preds.condition == "error")].set_index("id")
        others = [o for o in INSTRUCT if o != s]
        conf = conf_all[others].mean(axis=1).rename("confusability")
        d = e[["writer_id", "exact_match", "repaired_to_original", "minimal_pair"]].join(item).join(conf, how="inner")
        d["system"] = s
        frames.append(d)
    d = pd.concat(frames).reset_index()
    d["minimal_pair"] = d.minimal_pair.astype(int)
    preds_cols = ["minimal_pair", "log_freq_original", "log_freq_corrupted", "word_length",
                  "pos_first", "pos_last", "confusability"]
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    for outcome, col in (("faithful", "exact_match"), ("repair", "repaired_to_original")):
        d["y"] = d[col].astype(int)
        f = "y ~ " + " + ".join(preds_cols) + " + C(system)"
        res = smf.gee(f, groups="writer_id", data=d, family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
        ci = res.conf_int()
        for v in preds_cols:
            rows.append({"outcome": outcome, "covariate": v, "odds_ratio": float(np.exp(res.params[v])),
                         "or_lo": float(np.exp(ci.loc[v, 0])), "or_hi": float(np.exp(ci.loc[v, 1])),
                         "p": float(res.pvalues[v]), "n_obs": int(res.nobs),
                         "sd": float(d[v].std())})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    out.attrs["design"] = d
    return out


def repair_by_frequency(preds: pd.DataFrame, counts: Counter) -> pd.DataFrame:
    meta = pd.read_csv("dataset/metadata.csv", dtype={"id": str}).set_index("id")
    f = np.log10(1 + meta.word.str.lower().map(counts).fillna(0))
    terc = pd.qcut(f.rank(method="first"), 3, labels=["low", "mid", "high"])
    rows = []
    for s in VLMS:
        e = preds[(preds.system == s) & (preds.variant == DEFAULT) & (preds.condition == "error")].set_index("id")
        e = e.join(terc.rename("tercile"))
        for t, x in e.groupby("tercile", observed=True):
            rows.append({"system": s, "display_name": name(s), "tercile": t, "n": len(x),
                         "median_brown_count": float(10 ** f.loc[x.index].median() - 1),
                         "faithful": x.exact_match.mean(), "repair": x.repaired_to_original.mean()})
    return pd.DataFrame(rows)


def strict_scoring(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    p = preds[preds.variant == DEFAULT]
    for s, sub in p.groupby("system"):
        raw = sub.prediction.astype(str).str.strip()
        e, c = sub.condition == "error", sub.condition == "clean"
        r = {"system": s, "display_name": name(s)}
        r["faithful_normalised"] = sub[e].exact_match.mean()
        r["faithful_case_insensitive"] = (raw[e].str.lower() == sub[e].gt_text.str.lower()).mean()
        r["faithful_strict"] = (raw[e] == sub[e].gt_text).mean()
        r["repair_normalised"] = sub[e].repaired_to_original.mean()
        r["repair_strict"] = (raw[e] == sub[e].word).mean()
        r["clean_acc_normalised"] = sub[c].exact_match.mean()
        r["clean_acc_strict"] = (raw[c] == sub[c].gt_text).mean()
        # how often normalisation changes the output at all
        r["share_outputs_changed_by_normalisation"] = (raw.str.lower() != sub.pred_norm).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    preds = load()
    gl = glyph_readings()
    counts = brown_counts()
    outs = {
        "repair_confusability": repair_confusability(preds, gl),
        "covariates_gee": covariates(preds, gl, counts),
        "repair_by_frequency": repair_by_frequency(preds, counts),
        "strict_scoring": strict_scoring(preds),
    }
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 3)
    for k, df in outs.items():
        df.to_csv(OUT / f"{k}.csv", index=False)
        print(f"\n===== {k} =====")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
