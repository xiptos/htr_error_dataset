"""Score the returned human transcriptions (see make_annotation_packages.py).

Reads results/annotation/key.csv and every CSV in results/annotation/returned/,
and writes to results/revision/:

  human_per_annotator.csv   per annotator: on corrupted images, the share that
                            reproduces the written word, the original word
                            ("human repair"), something else, or is unreadable;
                            on clean images, the share that matches the word
  human_agreement.csv       Fleiss' kappa and pairwise exact agreement
  human_items.csv           per item: every answer, the majority reading, and
                            whether the majority reads the written word
  human_validated_models.csv
                            model faithful / repair rates on all items vs. on
                            the items whose written form the annotators confirm

Answers are compared case-insensitively, letters only ('?' kept for unreadable
letters), matching how model outputs are scored.

    python score_annotations.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from revision_stats import wilson  # noqa: E402
from systems import SYSTEMS_BY_NAME  # noqa: E402

ANN = Path("results/annotation")
OUT = Path("results/revision")


def norm(text: str, unreadable: int) -> str:
    if unreadable:
        return "<unreadable>"
    return re.sub(r"[^a-z?]", "", str(text).lower())


def fleiss_kappa(table: np.ndarray) -> float:
    """table: items x categories counts, same number of raters per item."""
    n = table.sum(axis=1)[0]
    p_j = table.sum(axis=0) / table.sum()
    P_i = ((table * (table - 1)).sum(axis=1)) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else np.nan


def main() -> None:
    key = pd.read_csv(ANN / "key.csv", dtype={"id": str})
    files = sorted((ANN / "returned").glob("*.csv"))
    if not files:
        raise SystemExit(f"no returned CSVs in {ANN / 'returned'}/")
    ans = pd.concat([pd.read_csv(f, dtype={"token": str, "text": str}, keep_default_na=False)
                     for f in files], ignore_index=True)
    ans = ans.drop_duplicates(["annotator", "token"], keep="last")
    ans["reading"] = [norm(t, u) for t, u in zip(ans.text, ans.unreadable)]
    d = ans.merge(key, on="token", how="inner")
    unknown = set(ans.token) - set(key.token)
    if unknown:
        print(f"WARNING: {len(unknown)} answers with tokens not in key.csv were ignored", file=sys.stderr)
    d["written"] = d.gt_written.str.lower()
    d["original"] = d.word.str.lower()
    OUT.mkdir(parents=True, exist_ok=True)
    annotators = sorted(d.annotator.unique())

    # --- per annotator
    rows = []
    for a in annotators:
        x = d[d.annotator == a]
        e, c = x[x.condition == "error"], x[x.condition == "clean"]
        r = {"annotator": a, "n_error": len(e), "n_clean": len(c),
             "error_reads_written": (e.reading == e.written).mean(),
             "error_reads_original": (e.reading == e.original).mean(),
             "error_unreadable": (e.reading == "<unreadable>").mean(),
             "error_has_question_mark": e.reading.str.contains(r"\?").mean(),
             "clean_reads_word": (c.reading == c.written).mean() if len(c) else np.nan,
             "median_sec_per_item": x.ms.median() / 1000}
        r["error_other"] = 1 - r["error_reads_written"] - r["error_reads_original"] - r["error_unreadable"]
        k = int((e.reading == e.written).sum())
        r["error_reads_written_lo"], r["error_reads_written_hi"] = wilson(k, len(e))
        rows.append(r)
    per_ann = pd.DataFrame(rows)
    per_ann.to_csv(OUT / "human_per_annotator.csv", index=False)

    # --- agreement (items answered by every annotator)
    wide = d.pivot_table(index=["id", "condition"], columns="annotator", values="reading", aggfunc="first")
    full = wide.dropna()
    agree_rows = []
    for cond in ("error", "clean", "all"):
        w = full if cond == "all" else full[full.index.get_level_values("condition") == cond]
        if len(w) == 0 or len(annotators) < 2:
            continue
        cats = sorted(set(w.to_numpy().ravel()))
        idx = {c: i for i, c in enumerate(cats)}
        table = np.zeros((len(w), len(cats)), dtype=int)
        for i, vals in enumerate(w.to_numpy()):
            for v in vals:
                table[i, idx[v]] += 1
        pair = {f"agree_{a}_{b}": float((w[a] == w[b]).mean()) for a, b in combinations(annotators, 2)}
        agree_rows.append({"subset": cond, "n_items": len(w), "n_annotators": len(annotators),
                           "fleiss_kappa": fleiss_kappa(table) if len(annotators) > 1 else np.nan,
                           "all_identical": float((w.nunique(axis=1) == 1).mean()), **pair})
    pd.DataFrame(agree_rows).to_csv(OUT / "human_agreement.csv", index=False)

    # --- per item majority
    items = key.set_index(["id", "condition"]).join(wide, how="inner")
    maj, support = [], []
    for vals in items[annotators].to_numpy():
        vals = [v for v in vals if isinstance(v, str)]
        if not vals:
            maj.append(None)
            support.append(0)
            continue
        (top, cnt), = Counter(vals).most_common(1)
        maj.append(top if cnt > len(vals) / 2 else None)
        support.append(cnt)
    items["majority"] = maj
    items["majority_support"] = support
    items["n_answers"] = items[annotators].notna().sum(axis=1)
    items["majority_is_written"] = items.majority == items.gt_written.str.lower()
    items["majority_is_original"] = items.majority == items.word.str.lower()
    items.reset_index().to_csv(OUT / "human_items.csv", index=False)

    # --- model metrics on the human-validated subset
    scored = Path("results/predictions_scored.csv")
    if scored.exists():
        p = pd.read_csv(scored, dtype={"id": str}, keep_default_na=False)
        for col in ("exact_match", "repaired_to_original"):
            p[col] = p[col].astype(str).str.lower().eq("true")
        err_items = items.xs("error", level="condition")
        validated = set(err_items.index[err_items.majority_is_written])
        rated = set(err_items.index[err_items.n_answers > 0])
        rows = []
        for (system, variant), sub in p[p.condition == "error"].groupby(["system", "variant"]):
            sub = sub[sub.id.isin(rated)]
            v = sub[sub.id.isin(validated)]
            rows.append({"system": system, "display_name": SYSTEMS_BY_NAME[system].display_name
                         if system in SYSTEMS_BY_NAME else system, "variant": variant,
                         "n_rated": len(sub), "n_validated": len(v),
                         "faithful_rated": sub.exact_match.mean(), "faithful_validated": v.exact_match.mean(),
                         "repair_rated": sub.repaired_to_original.mean(),
                         "repair_validated": v.repaired_to_original.mean()})
        pd.DataFrame(rows).to_csv(OUT / "human_validated_models.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 3)
    print(per_ann.to_string(index=False))
    print(pd.DataFrame(agree_rows).to_string(index=False))
    e = items.xs("error", level="condition")
    print(f"\ncorrupted items with a majority reading: {e.majority.notna().sum()} / {len(e)}; "
          f"majority reads the written word: {e.majority_is_written.sum()}; "
          f"majority reads the original word: {e.majority_is_original.sum()}")
    print(f"Wrote {OUT}/human_*.csv")


if __name__ == "__main__":
    main()
