"""Statistics added for the manuscript revision (ARRAY-D-26-07844).

Works only from existing predictions (results/predictions_scored.csv, made by
results.ipynb) and dataset/metadata.csv. It runs no model.

Usage:
    .venv/bin/python revision_stats.py [--boot 2000] [--seed 0]

Writes results/revision/:
  rates_ci.csv               faithful / repair / CER per (system, variant) with
                             Wilson CIs and writer-clustered bootstrap CIs
  lexicality_2x2.csv         faithful and repair rates on minimal pairs vs.
                             non-word corruptions, with CIs and Fisher tests
  lexicality_gee.csv         pooled logistic GEE (clustered by writer):
                             outcome ~ minimal_pair + system, VLMs, default prompt
  mcnemar_prompts.csv        each prompt vs. the system's default (paired, Holm)
  mcnemar_systems.csv        pairwise system comparisons, default prompt (Holm)
  error_taxonomy.csv         breakdown of corrupted-image outputs
  lexicalisation_clean_vs_error.csv
                             rate of "some other real word" outputs, clean vs. corrupted
  splice_context_control.csv errors at the *untouched* positions, clean vs.
                             corrupted image (partial control for splicing artefacts)
  lexical_chance_baseline.csv
                             do misreads of the spliced glyph land on real words above chance?
  identity_control.csv       splicing-artefact control (needs generate_controls.py and
                             evaluate.py --conditions identity,self, see run_controls.sh)
  legibility_control.csv     visual-legibility control (needs run_glyphs.sh): can the system
                             read the inserted glyph alone, and repair rates given that it can
  prompt_clean_cost.csv      effect of each prompt on clean-image CER / accuracy
  figures/*.pdf|png
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

sys.path.insert(0, str(Path(__file__).parent))
from systems import SYSTEMS_BY_NAME  # noqa: E402
from textmetrics import load_english_wordset  # noqa: E402

OUT = Path("results/revision")
FIG = OUT / "figures"
DEFAULT = "default"
Z = 1.959963984540054


# ---------------------------------------------------------------- helpers

def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + Z**2 / n
    c = (p + Z**2 / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def holm(pvals: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values (same index as input)."""
    p = pvals.to_numpy(dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return pd.Series(adj, index=pvals.index)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact (binomial) McNemar test on paired booleans. Returns (b_only, a_only, p)."""
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    n = a_only + b_only
    p = 1.0 if n == 0 else binomtest(a_only, n, 0.5).pvalue
    return b_only, a_only, p


class ClusterBootstrap:
    """Resample writers with replacement; reuse the same draws for every statistic."""

    def __init__(self, writers: pd.Series, n_boot: int, seed: int):
        self.ids = np.asarray(writers)
        self.uniq = np.unique(self.ids)
        rng = np.random.default_rng(seed)
        self.draws = rng.integers(0, len(self.uniq), size=(n_boot, len(self.uniq)))
        # Map each writer to the row indices of a frame indexed in self.ids order.
        self.pos = {w: np.flatnonzero(self.ids == w) for w in self.uniq}

    def ci(self, values: np.ndarray, stat=np.mean) -> tuple[float, float]:
        """values aligned with the writers vector given at construction."""
        groups = [values[self.pos[w]] for w in self.uniq]
        sums = np.array([g.sum() for g in groups])
        counts = np.array([len(g) for g in groups])
        if stat is np.mean:
            est = sums[self.draws].sum(axis=1) / counts[self.draws].sum(axis=1)
        else:  # generic, slower
            est = np.array([stat(np.concatenate([groups[i] for i in d])) for d in self.draws])
        return tuple(np.nanpercentile(est, [2.5, 97.5]))

    def ci_diff(self, v1: np.ndarray, m1: np.ndarray, v2: np.ndarray, m2: np.ndarray):
        """CI of mean(v1[m1]) - mean(v2[m2]), both aligned with the writers vector."""
        def agg(v, m):
            s = np.array([v[self.pos[w]][m[self.pos[w]]].sum() for w in self.uniq])
            c = np.array([m[self.pos[w]].sum() for w in self.uniq])
            return s[self.draws].sum(axis=1) / np.maximum(1, c[self.draws].sum(axis=1))
        d = agg(v1, m1) - agg(v2, m2)
        return tuple(np.nanpercentile(d, [2.5, 97.5]))


def name(s: str) -> str:
    return SYSTEMS_BY_NAME[s].display_name


# ---------------------------------------------------------------- loading

def load() -> pd.DataFrame:
    preds = pd.read_csv("results/predictions_scored.csv", dtype={"id": str},
                        keep_default_na=False, na_values=[])
    meta = pd.read_csv("dataset/metadata.csv", dtype={"id": str})
    preds = preds.merge(meta[["id", "writer_id", "letter_index"]], on="id", how="left")
    for col in ("exact_match", "repaired_to_original", "minimal_pair"):
        preds[col] = preds[col].astype(str).str.lower().eq("true")
    preds["pred_norm"] = preds["pred_norm"].astype(str)
    preds["kind"] = preds["system"].map(lambda s: SYSTEMS_BY_NAME[s].kind)
    # Higher-precision re-runs of quantised models are a separate check
    # (quick_score2.py), not systems under comparison: keep them out of every
    # test family and pooled model.
    preds = preds[preds["kind"] != "vlm_precision_check"].copy()
    words = load_english_wordset()
    preds["pred_is_word"] = preds["pred_norm"].isin(words)
    preds["error_is_word"] = preds["error_word"].str.lower().isin(words)
    return preds.sort_values(["system", "variant", "condition", "id"]).reset_index(drop=True)


def pivot(preds: pd.DataFrame, system: str, variant: str, cond: str) -> pd.DataFrame:
    sub = preds[(preds.system == system) & (preds.variant == variant) & (preds.condition == cond)]
    return sub.set_index("id").sort_index()


# ---------------------------------------------------------------- analyses

def rates_ci(preds, cb_factory) -> pd.DataFrame:
    rows = []
    for (system, variant), sub in preds.groupby(["system", "variant"]):
        clean = sub[sub.condition == "clean"].sort_values("id")
        err = sub[sub.condition == "error"].sort_values("id")
        cb = cb_factory(err["writer_id"])
        n = len(err)
        row = {"system": system, "display_name": name(system), "variant": variant, "n": n}
        for metric, col, frame in [
            ("faithful", "exact_match", err),
            ("repair", "repaired_to_original", err),
            ("cer_error", "cer", err),
            ("cer_clean", "cer", clean),
            ("acc_clean", "exact_match", clean),
        ]:
            v = frame[col].to_numpy(dtype=float)
            row[metric] = v.mean()
            lo, hi = cb.ci(v)
            row[f"{metric}_boot_lo"], row[f"{metric}_boot_hi"] = lo, hi
            if metric in ("faithful", "repair", "acc_clean"):
                lo, hi = wilson(int(v.sum()), len(v))
                row[f"{metric}_wilson_lo"], row[f"{metric}_wilson_hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def lexicality(preds, cb_factory) -> pd.DataFrame:
    rows = []
    err = preds[preds.condition == "error"]
    for (system, variant), sub in err.groupby(["system", "variant"]):
        sub = sub.sort_values("id")
        cb = cb_factory(sub["writer_id"])
        mp = sub["minimal_pair"].to_numpy()
        row = {"system": system, "display_name": name(system), "variant": variant,
               "n_minimal_pair": int(mp.sum()), "n_nonword": int((~mp).sum())}
        for metric, col in [("faithful", "exact_match"), ("repair", "repaired_to_original")]:
            v = sub[col].to_numpy()
            k1, n1 = int(v[mp].sum()), int(mp.sum())
            k0, n0 = int(v[~mp].sum()), int((~mp).sum())
            row[f"{metric}_mp"] = k1 / n1
            row[f"{metric}_mp_lo"], row[f"{metric}_mp_hi"] = wilson(k1, n1)
            row[f"{metric}_nonword"] = k0 / n0
            row[f"{metric}_nonword_lo"], row[f"{metric}_nonword_hi"] = wilson(k0, n0)
            row[f"{metric}_diff_mp_minus_nonword"] = k1 / n1 - k0 / n0
            lo, hi = cb.ci_diff(v.astype(float), mp, v.astype(float), ~mp)
            row[f"{metric}_diff_boot_lo"], row[f"{metric}_diff_boot_hi"] = lo, hi
            odds, p = fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])
            row[f"{metric}_fisher_or"], row[f"{metric}_fisher_p"] = odds, p
        rows.append(row)
    out = pd.DataFrame(rows)
    for metric in ("faithful", "repair"):
        out[f"{metric}_fisher_p_holm"] = holm(out[f"{metric}_fisher_p"])
    return out


def lexicality_gee(preds) -> pd.DataFrame:
    """Pooled test over the instruction-following + OCR VLMs, default prompt."""
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError:
        print("statsmodels not installed -- skipping lexicality_gee.csv", file=sys.stderr)
        return pd.DataFrame()
    d = preds[(preds.condition == "error") & (preds.variant == DEFAULT) & (preds.kind == "vlm")].copy()
    d = d[d.system != "deepseek_ocr"]  # near-chance clean accuracy; reported separately
    d["mp"] = d["minimal_pair"].astype(int)
    rows = []
    for outcome, col in [("faithful", "exact_match"), ("repair", "repaired_to_original")]:
        d["y"] = d[col].astype(int)
        model = smf.gee("y ~ mp + C(system)", groups="writer_id", data=d,
                        family=sm.families.Binomial(),
                        cov_struct=sm.cov_struct.Exchangeable())
        res = model.fit()
        b, se = res.params["mp"], res.bse["mp"]
        rows.append({"outcome": outcome, "n_obs": len(d), "n_writers": d.writer_id.nunique(),
                     "systems": ";".join(sorted(d.system.unique())),
                     "odds_ratio_mp": np.exp(b), "or_lo": np.exp(b - Z * se),
                     "or_hi": np.exp(b + Z * se), "p": res.pvalues["mp"]})
    return pd.DataFrame(rows)


def mcnemar_prompts(preds) -> pd.DataFrame:
    rows = []
    for system in sorted(preds.system.unique()):
        variants = sorted(set(preds[preds.system == system].variant) - {DEFAULT})
        for cond, metrics in [("error", [("faithful", "exact_match"), ("repair", "repaired_to_original")]),
                              ("clean", [("acc_clean", "exact_match")])]:
            base = pivot(preds, system, DEFAULT, cond)
            for variant in variants:
                alt = pivot(preds, system, variant, cond).reindex(base.index)
                for metric, col in metrics:
                    a, b = base[col].to_numpy(bool), alt[col].to_numpy(bool)
                    gained, lost, p = mcnemar_exact(a, b)
                    rows.append({"system": system, "display_name": name(system), "variant": variant,
                                 "metric": metric, "default": a.mean(), "variant_rate": b.mean(),
                                 "diff_pts": 100 * (b.mean() - a.mean()),
                                 "only_variant": gained, "only_default": lost, "p": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby("metric", group_keys=False)["p"].apply(holm)
    return out


def mcnemar_systems(preds) -> pd.DataFrame:
    rows = []
    systems = sorted(preds[preds.variant == DEFAULT].system.unique())
    piv = {s: pivot(preds, s, DEFAULT, "error") for s in systems}
    for s1, s2 in combinations(systems, 2):
        a = piv[s1]
        b = piv[s2].reindex(a.index)
        for metric, col in [("faithful", "exact_match"), ("repair", "repaired_to_original")]:
            x, y = a[col].to_numpy(bool), b[col].to_numpy(bool)
            only_b, only_a, p = mcnemar_exact(x, y)
            rows.append({"system_a": s1, "system_b": s2, "metric": metric,
                         "rate_a": x.mean(), "rate_b": y.mean(),
                         "diff_pts_b_minus_a": 100 * (y.mean() - x.mean()),
                         "only_a": only_a, "only_b": only_b, "p": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby("metric", group_keys=False)["p"].apply(holm)
    return out


def classify(pred: str, written: str, original: str, idx: int, is_word: bool) -> str:
    if pred == written:
        return "faithful"
    if pred == original:
        return "repaired"
    if pred == "":
        return "empty"
    if is_word:
        return "other_real_word"
    if len(pred) != len(written):
        return "length_change"
    diffs = {i for i, (p, w) in enumerate(zip(pred, written)) if p != w}
    if diffs == {idx}:
        return "misread_corrupted_glyph_only"
    if idx not in diffs:
        return "errors_elsewhere_only"
    return "corrupted_glyph_and_elsewhere"


TAXONOMY_ORDER = ["faithful", "repaired", "other_real_word", "misread_corrupted_glyph_only",
                  "corrupted_glyph_and_elsewhere", "errors_elsewhere_only", "length_change", "empty"]


def taxonomy(preds) -> pd.DataFrame:
    err = preds[preds.condition == "error"].copy()
    err["category"] = [
        classify(p, w.lower(), o.lower(), int(i), iw)
        for p, w, o, i, iw in zip(err.pred_norm, err.error_word, err.word, err.letter_index, err.pred_is_word)
    ]
    tab = (err.groupby(["system", "variant"])["category"].value_counts(normalize=True)
           .unstack(fill_value=0.0).reindex(columns=TAXONOMY_ORDER, fill_value=0.0).reset_index())
    tab.insert(1, "display_name", tab.system.map(name))
    return tab


def lexicalisation(preds) -> pd.DataFrame:
    """Share of outputs that are a real word other than the written one (and, on
    corrupted images, other than the original). On clean images this is the base
    rate of word-for-word substitution; the excess on corrupted images is attributable
    to the corruption."""
    rows = []
    for (system, variant), sub in preds.groupby(["system", "variant"]):
        r = {"system": system, "display_name": name(system), "variant": variant}
        for cond in ("clean", "error"):
            c = sub[sub.condition == cond]
            other_word = c.pred_is_word & ~c.exact_match & ~c.repaired_to_original
            r[f"other_word_{cond}"] = other_word.mean()
            r[f"other_word_{cond}_among_errors"] = other_word[~c.exact_match].mean()
        e = sub[sub.condition == "error"]
        r["word_output_error_nonword_items"] = e[~e.error_is_word].pred_is_word.mean()
        r["lexical_capture_error"] = r["other_word_error"] + e.repaired_to_original.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def splice_context(preds) -> pd.DataFrame:
    """Errors at positions the splice did NOT touch. Restricted to items where both
    the clean and corrupted outputs have the original word length, so positions
    align. If splicing introduced artefacts that disturb the neighbouring letters,
    the corrupted image should show more errors at these positions than the clean one."""
    rows = []
    for (system, variant), sub in preds[preds.variant == DEFAULT].groupby(["system", "variant"]):
        c = sub[sub.condition == "clean"].set_index("id").sort_index()
        e = sub[sub.condition == "error"].set_index("id").reindex(c.index)
        L = c.word.str.len()
        ok = (c.pred_norm.str.len() == L) & (e.pred_norm.str.len() == L)
        n_pos = 0
        err_c = err_e = 0
        item_c = item_e = 0
        item_e_word = item_e_nonword = n_word = n_nonword = 0
        for i in c.index[ok]:
            w = c.at[i, "word"].lower()
            idx = int(c.at[i, "letter_index"])
            pc, pe = c.at[i, "pred_norm"], e.at[i, "pred_norm"]
            pos = [j for j in range(len(w)) if j != idx]
            ec = sum(pc[j] != w[j] for j in pos)
            ee = sum(pe[j] != w[j] for j in pos)
            n_pos += len(pos)
            err_c += ec
            err_e += ee
            item_c += ec > 0
            item_e += ee > 0
            if e.at[i, "pred_is_word"]:
                n_word += 1
                item_e_word += ee > 0
            else:
                n_nonword += 1
                item_e_nonword += ee > 0
        n_items = int(ok.sum())
        # paired item-level test
        flags_c, flags_e = [], []
        for i in c.index[ok]:
            w = c.at[i, "word"].lower()
            idx = int(c.at[i, "letter_index"])
            flags_c.append(any(c.at[i, "pred_norm"][j] != w[j] for j in range(len(w)) if j != idx))
            flags_e.append(any(e.at[i, "pred_norm"][j] != w[j] for j in range(len(w)) if j != idx))
        _, _, p = mcnemar_exact(np.array(flags_c, bool), np.array(flags_e, bool))
        rows.append({"system": system, "display_name": name(system), "n_items_aligned": n_items,
                     "share_items_aligned": n_items / len(c),
                     "untouched_char_err_clean": err_c / max(1, n_pos),
                     "untouched_char_err_error": err_e / max(1, n_pos),
                     "items_with_untouched_err_clean": item_c / max(1, n_items),
                     "items_with_untouched_err_error": item_e / max(1, n_items),
                     "items_untouched_err_error_when_output_is_word": item_e_word / max(1, n_word),
                     "items_untouched_err_error_when_output_is_nonword": item_e_nonword / max(1, n_nonword),
                     "share_untouched_err_items_with_word_output":
                         item_e_word / max(1, item_e_word + item_e_nonword),
                     "mcnemar_p": p})
    out = pd.DataFrame(rows)
    out["mcnemar_p_holm"] = holm(out["mcnemar_p"])
    return out


def lexical_chance(preds) -> pd.DataFrame:
    """Do misreads of the spliced glyph land on real words more often than chance?

    Takes corrupted-image outputs that differ from the written word ONLY at the
    spliced position (same length, every other letter correct). Observed: the share
    of those outputs that are dictionary words (repairs included). Chance: for the
    same items, the share of the 25 alternative letters at that position that would
    give a dictionary word. A visual-only reader that confuses the glyph with a
    random other letter would match the chance share."""
    words = load_english_wordset()
    letters = "abcdefghijklmnopqrstuvwxyz"
    err = preds[(preds.condition == "error")].copy()
    rows = []
    for (system, variant), sub in err.groupby(["system", "variant"]):
        obs, chance, rep = [], [], []
        for pred, w, o, i in zip(sub.pred_norm, sub.error_word.str.lower(), sub.word.str.lower(),
                                 sub.letter_index.astype(int)):
            if len(pred) != len(w) or pred == w:
                continue
            if any(pred[j] != w[j] for j in range(len(w)) if j != i):
                continue
            alts = [w[:i] + c + w[i + 1:] for c in letters if c != w[i]]
            obs.append(pred in words)
            rep.append(pred == o)
            chance.append(np.mean([a in words for a in alts]))
        n = len(obs)
        k = int(np.sum(obs))
        exp = float(np.sum(chance))
        # one-sided Poisson-binomial approx via normal; report also exact-ish ratio
        var = float(np.sum(np.array(chance) * (1 - np.array(chance)))) if n else np.nan
        zstat = (k - exp) / np.sqrt(var) if n and var > 0 else np.nan
        from scipy.stats import norm
        rows.append({"system": system, "display_name": name(system), "variant": variant,
                     "n_glyph_only_misreads": n,
                     "observed_word_share": k / n if n else np.nan,
                     "observed_repair_share": float(np.mean(rep)) if n else np.nan,
                     "chance_word_share": exp / n if n else np.nan,
                     "ratio_observed_to_chance": (k / exp) if n and exp > 0 else np.nan,
                     "z": zstat, "p_one_sided": norm.sf(zstat) if n else np.nan})
    return pd.DataFrame(rows)


CONTROL_DIR = Path("results/predictions_controls")
CONTROL_META = Path("dataset/controls/metadata.csv")


def _untouched_error(pred: str, word: str, idx: int) -> float:
    """1 if a same-length output errs at a letter the splice did not touch, 0 if not,
    NaN when the lengths differ (positions cannot be aligned)."""
    if len(pred) != len(word):
        return np.nan
    return float(any(pred[j] != word[j] for j in range(len(word)) if j != idx))


def _spliced_letter_ok(pred: str, target: str, idx: int) -> float:
    if len(pred) != len(target):
        return np.nan
    return float(pred[idx] == target[idx])


def identity_control(preds: pd.DataFrame) -> pd.DataFrame:
    """Splicing-artefact control (generate_controls.py): clean vs. self splice vs.
    identity splice vs. corrupted image, on the items that have an identity splice."""
    if not CONTROL_DIR.exists() or not CONTROL_META.exists():
        print("no control predictions -- skipping identity_control.csv", file=sys.stderr)
        return pd.DataFrame()
    from textmetrics import normalize_prediction
    cmeta = pd.read_csv(CONTROL_META, dtype={"id": str}, keep_default_na=False)
    ids_identity = set(cmeta.loc[cmeta.identity_image != "", "id"])
    words = load_english_wordset()
    rows = []
    for path in sorted(CONTROL_DIR.glob("*.csv")):
        system = path.stem
        if system not in SYSTEMS_BY_NAME:
            continue
        c = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
        if c.empty:
            continue
        c["pred_norm"] = [normalize_prediction(x, SYSTEMS_BY_NAME[system].cleanup) for x in c.prediction]
        base = preds[(preds.system == system) & (preds.variant == DEFAULT)][
            ["id", "condition", "pred_norm", "word", "error_word", "letter_index", "writer_id"]]
        c = c.merge(base[base.condition == "clean"][["id", "word", "error_word", "letter_index", "writer_id"]],
                    on="id", how="left")
        allp = pd.concat([base, c[["id", "condition", "pred_norm", "word", "error_word",
                                   "letter_index", "writer_id"]]], ignore_index=True)
        allp = allp[allp.id.isin(ids_identity)]
        w = allp.word.str.lower()
        target = np.where(allp.condition == "error", allp.error_word.str.lower(), w)
        allp["correct"] = allp.pred_norm.to_numpy() == target
        allp["untouched_err"] = [_untouched_error(p, x, int(i)) for p, x, i in
                                 zip(allp.pred_norm, w, allp.letter_index)]
        allp["spliced_ok"] = [_spliced_letter_ok(p, t, int(i)) for p, t, i in
                              zip(allp.pred_norm, target, allp.letter_index)]
        allp["other_word"] = allp.pred_norm.isin(words) & ~allp.correct & (allp.pred_norm != w)
        piv = {k: g.set_index("id").sort_index() for k, g in allp.groupby("condition")}
        if not {"clean", "self", "identity", "error"} <= piv.keys():
            continue
        ids = sorted(set.intersection(*(set(piv[k].index) for k in ("clean", "self", "identity", "error"))))
        r = {"system": system, "display_name": name(system), "n_items": len(ids)}
        for cond in ("clean", "self", "identity", "error"):
            d = piv[cond].loc[ids]
            r[f"acc_{cond}"] = d.correct.mean()
            r[f"untouched_err_{cond}"] = d.untouched_err.mean()
            r[f"spliced_letter_ok_{cond}"] = d.spliced_ok.mean()
            r[f"other_word_{cond}"] = d.other_word.mean()
        # paired tests on the item level
        for a_, b_ in (("clean", "self"), ("clean", "identity"), ("identity", "error")):
            x = piv[a_].loc[ids].correct.to_numpy(bool)
            y = piv[b_].loc[ids].correct.to_numpy(bool)
            r[f"p_acc_{a_}_vs_{b_}"] = mcnemar_exact(x, y)[2]
            ux = piv[a_].loc[ids].untouched_err
            uy = piv[b_].loc[ids].untouched_err
            m = ux.notna() & uy.notna()
            r[f"p_untouched_{a_}_vs_{b_}"] = mcnemar_exact(ux[m].to_numpy(bool), uy[m].to_numpy(bool))[2]
        # share of the clean -> corrupted accuracy drop already caused by an identity splice
        total = r["acc_clean"] - r["acc_error"]
        r["artefact_share_of_drop"] = (r["acc_clean"] - r["acc_identity"]) / total if total > 0 else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    for col in [c for c in out.columns if c.startswith("p_")]:
        out[col + "_holm"] = holm(out[col])
    return out


GLYPH_DIR = Path("results/predictions_glyphs")


def legibility_control(preds: pd.DataFrame) -> pd.DataFrame:
    """Visual-legibility control (extract_glyphs.py): can the system read the inserted
    glyph on its own, and does repair persist on items where it can?"""
    if not GLYPH_DIR.exists():
        print("no glyph predictions -- skipping legibility_control.csv", file=sys.stderr)
        return pd.DataFrame()
    from textmetrics import normalize_prediction
    rows = []
    for path in sorted(GLYPH_DIR.glob("*.csv")):
        system = path.stem
        if system not in SYSTEMS_BY_NAME:
            continue
        g = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
        if g.empty:
            continue
        g["ok"] = [normalize_prediction(x, SYSTEMS_BY_NAME[system].cleanup) == str(t).lower()
                   for x, t in zip(g.prediction, g.gt_text)]
        leg = g.pivot_table(index="id", columns="condition", values="ok", aggfunc="first")
        err = preds[(preds.system == system) & (preds.variant == DEFAULT) & (preds.condition == "error")]
        d = err.set_index("id").join(leg, how="inner")
        if not {"glyph_new", "glyph_orig"} <= set(d.columns):
            continue
        d = d.dropna(subset=["glyph_new", "glyph_orig"])
        new_ok = d.glyph_new.astype(bool).to_numpy()
        both_ok = new_ok & d.glyph_orig.astype(bool).to_numpy()
        r = {"system": system, "display_name": name(system), "n": len(d),
             "legible_new": new_ok.mean(), "legible_orig": d.glyph_orig.astype(bool).mean()}
        r["legible_new_lo"], r["legible_new_hi"] = wilson(int(new_ok.sum()), len(d))
        for metric, col in (("faithful", "exact_match"), ("repair", "repaired_to_original")):
            v = d[col].to_numpy(bool)
            k1, n1 = int(v[new_ok].sum()), int(new_ok.sum())
            k0, n0 = int(v[~new_ok].sum()), int((~new_ok).sum())
            r[f"{metric}_if_legible"] = k1 / n1 if n1 else np.nan
            r[f"{metric}_if_legible_lo"], r[f"{metric}_if_legible_hi"] = wilson(k1, n1)
            r[f"{metric}_if_illegible"] = k0 / n0 if n0 else np.nan
            r[f"{metric}_fisher_p"] = fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])[1] if n1 and n0 else np.nan
            kb, nb = int(v[both_ok].sum()), int(both_ok.sum())
            r[f"{metric}_if_both_legible"] = kb / nb if nb else np.nan
        # share of all repairs that happen on items whose inserted glyph the system can read
        rep = d.repaired_to_original.to_numpy(bool)
        r["share_of_repairs_on_legible"] = (rep & new_ok).sum() / rep.sum() if rep.sum() else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    for m in ("faithful", "repair"):
        out[f"{m}_fisher_p_holm"] = holm(out[f"{m}_fisher_p"].fillna(1.0))
    return out


def prompt_clean_cost(rates: pd.DataFrame) -> pd.DataFrame:
    base = rates[rates.variant == DEFAULT].set_index("system")
    v = rates[rates.variant != DEFAULT].copy()
    for m in ("cer_clean", "acc_clean", "faithful", "repair"):
        v[f"{m}_default"] = v.system.map(base[m])
        v[f"{m}_delta_pts"] = 100 * (v[m] - v[f"{m}_default"])
    cols = ["system", "display_name", "variant"] + [c for c in v.columns if c.endswith(("_default", "_delta_pts"))]
    return v[cols]


# ---------------------------------------------------------------- figures

def figures(rates, lex, tax):
    import matplotlib.pyplot as plt
    from plotting import apply_style, style_ax, save_fig, AQUA, RED, VIOLET, GREEN, BLUE, ORANGE, \
        YELLOW, MAGENTA, INK_MUTED, GRIDLINE

    apply_style()
    d = rates[rates.variant == DEFAULT].sort_values("cer_error")
    x = np.arange(len(d))

    # Faithful vs repair with writer-clustered 95% CIs (replaces fig 2)
    fig, ax = plt.subplots(figsize=(9, 4))
    for off, m, col, lab in [(-0.2, "faithful", AQUA, "Faithful (reads the written word)"),
                             (0.2, "repair", RED, "Repaired (returns the original word)")]:
        y = d[m] * 100
        err = np.vstack([y - d[f"{m}_boot_lo"] * 100, d[f"{m}_boot_hi"] * 100 - y])
        ax.bar(x + off, y, width=0.4, color=col, label=lab, yerr=err, capsize=2,
               error_kw={"elinewidth": 0.8, "ecolor": "#333333"})
    ax.set_xticks(x)
    ax.set_xticklabels(d.display_name, rotation=35, ha="right")
    ax.set_ylabel("Share of corrupted-image predictions (%)")
    style_ax(ax)
    ax.legend(frameon=False)
    save_fig(fig, "rev_fig_faithful_repair_ci", FIG)
    plt.close(fig)

    # 2x2 lexicality (replaces fig 3)
    l = lex[lex.variant == DEFAULT].set_index("system").loc[d.system]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, m, title in [(axes[0], "faithful", "Faithful rate"), (axes[1], "repair", "Repair rate")]:
        for off, grp, col, lab in [(-0.2, "mp", VIOLET, "Corruption is a real word (minimal pair)"),
                                   (0.2, "nonword", GREEN, "Corruption is a non-word")]:
            y = l[f"{m}_{grp}"] * 100
            err = np.vstack([y - l[f"{m}_{grp}_lo"] * 100, l[f"{m}_{grp}_hi"] * 100 - y])
            ax.bar(x + off, y, width=0.4, color=col, label=lab, yerr=err, capsize=2,
                   error_kw={"elinewidth": 0.8, "ecolor": "#333333"})
        ax.set_xticks(x)
        ax.set_xticklabels(l.display_name, rotation=40, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("%")
        style_ax(ax)
    axes[0].legend(frameon=False, fontsize=8)
    save_fig(fig, "rev_fig_lexicality_2x2", FIG)
    plt.close(fig)

    # Taxonomy, stacked
    t = tax[tax.variant == DEFAULT].set_index("system").loc[d.system]
    colors = [AQUA, RED, VIOLET, ORANGE, YELLOW, BLUE, MAGENTA, INK_MUTED]
    labels = {"faithful": "Faithful", "repaired": "Repaired to original",
              "other_real_word": "Other real word", "misread_corrupted_glyph_only": "Corrupted glyph misread only",
              "corrupted_glyph_and_elsewhere": "Corrupted glyph + other positions",
              "errors_elsewhere_only": "Other positions only", "length_change": "Length change (non-word)",
              "empty": "Empty / no letters"}
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bottom = np.zeros(len(t))
    for cat, col in zip(TAXONOMY_ORDER, colors):
        y = t[cat].to_numpy() * 100
        ax.bar(x, y, bottom=bottom, color=col, label=labels[cat], width=0.7)
        bottom += y
    ax.set_xticks(x)
    ax.set_xticklabels(t.display_name, rotation=35, ha="right")
    ax.set_ylabel("Share of corrupted-image predictions (%)")
    ax.set_ylim(0, 100)
    style_ax(ax)
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    save_fig(fig, "rev_fig_error_taxonomy", FIG)
    plt.close(fig)


def control_figure(ctrl: pd.DataFrame):
    import matplotlib.pyplot as plt
    from plotting import apply_style, style_ax, save_fig, BLUE, AQUA, YELLOW, ORANGE

    apply_style()
    d = ctrl.sort_values("acc_error", ascending=False)
    x = np.arange(len(d))
    conds = [("clean", BLUE, "Clean"), ("self", AQUA, "Self splice"),
             ("identity", YELLOW, "Identity splice"), ("error", ORANGE, "Corrupted (faithful)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, prefix, ylab in [(axes[0], "acc_", "Word read correctly (%)"),
                             (axes[1], "untouched_err_", "Error at an untouched letter (%)")]:
        for i, (cond, col, lab) in enumerate(conds):
            ax.bar(x + (i - 1.5) * 0.2, d[prefix + cond] * 100, width=0.2, color=col, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels(d.display_name, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel(ylab)
        style_ax(ax)
    axes[0].legend(frameon=False, fontsize=8)
    save_fig(fig, "rev_fig_splice_control", FIG)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    preds = load()
    cb_cache: dict = {}

    def cb_factory(writers: pd.Series) -> ClusterBootstrap:
        key = tuple(writers)
        if key not in cb_cache:
            cb_cache[key] = ClusterBootstrap(writers, args.boot, args.seed)
        return cb_cache[key]

    rates = rates_ci(preds, cb_factory)
    lex = lexicality(preds, cb_factory)
    tax = taxonomy(preds)
    outputs = {
        "rates_ci": rates,
        "lexicality_2x2": lex,
        "lexicality_gee": lexicality_gee(preds),
        "mcnemar_prompts": mcnemar_prompts(preds),
        "mcnemar_systems": mcnemar_systems(preds),
        "error_taxonomy": tax,
        "lexicalisation_clean_vs_error": lexicalisation(preds),
        "splice_context_control": splice_context(preds),
        "lexical_chance_baseline": lexical_chance(preds),
        "prompt_clean_cost": prompt_clean_cost(rates),
        "identity_control": identity_control(preds),
        "legibility_control": legibility_control(preds),
    }
    for k, df in outputs.items():
        if not df.empty:
            df.to_csv(OUT / f"{k}.csv", index=False)
    figures(rates, lex, tax)
    if not outputs["identity_control"].empty:
        control_figure(outputs["identity_control"])

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 3)
    for k, df in outputs.items():
        print(f"\n===== {k} =====")
        print(df.to_string(index=False) if len(df) < 60 else df.head(60).to_string(index=False))
    print(f"\nWrote {OUT}/")


if __name__ == "__main__":
    main()
