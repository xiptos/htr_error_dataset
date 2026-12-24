"""Quick scoring of the second-round runs (TrOCR, precision checks, ablation)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
sys.path.insert(0, ".")
from systems import SYSTEMS_BY_NAME
from textmetrics import normalize_prediction

meta = pd.read_csv("dataset/metadata.csv", dtype={"id": str}).set_index("id")
split = json.load(open("results/crnn/split.json"))["benchmark_forms_by_split"]
unseen = set(split["validation"]) | set(split["test"])
meta["unseen"] = meta.writer_id.isin(unseen)
P = Path("results/predictions")

def score(f, sysname):
    d = pd.read_csv(f, dtype={"id": str}, keep_default_na=False)
    d = d[d.condition.isin(["clean", "error"])]
    cl = SYSTEMS_BY_NAME[sysname].cleanup
    d["n"] = [normalize_prediction(x, cl) for x in d.prediction]
    d = d.join(meta[["word", "error_word", "unseen"]], on="id")
    c = d[d.condition == "clean"].set_index("id"); e = d[d.condition == "error"].set_index("id")
    e["faith"] = e.n == e.error_word.str.lower(); e["rep"] = e.n == e.word.str.lower()
    c["acc"] = c.n == c.word.str.lower()
    return c, e

def row(c, e, label):
    return {"run": label, "n_err": len(e), "clean": c.acc.mean(), "faithful": e.faith.mean(), "repair": e.rep.mean(),
            "clean_unseen": c[c.unseen].acc.mean(), "faith_unseen": e[e.unseen].faith.mean(), "rep_unseen": e[e.unseen].rep.mean()}

def mcn(a, b):
    a, b = a.astype(bool), b.astype(bool); n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    return binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0

rows = []
for s in ["trocr_base", "trocr_large", "crnn_greedy", "glm_4_6v"]:
    rows.append(row(*score(P / f"{s}.csv", s), s))
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\nprecision checks (higher precision vs quantised)")
for hi, lo in [("qwen3_vl_30b_a3b_bf16", "qwen3_vl_30b_a3b"), ("glm_4_6v_flash_bf16", "glm_4_6v_flash"), ("glm_4_6v_6bit", "glm_4_6v")]:
    f = P / f"{hi}.csv"
    if not f.exists(): print(hi, "not run yet"); continue
    ch, eh = score(f, hi); cq, eq = score(P / f"{lo}.csv", lo)
    ids = eh.index.intersection(eq.index); cid = ch.index.intersection(cq.index)
    print(f"{hi:24s} faithful {eh.faith[ids].mean():.3f} vs {eq.faith[ids].mean():.3f} (p={mcn(eh.faith[ids], eq.faith[ids]):.3f})  "
          f"repair {eh.rep[ids].mean():.3f} vs {eq.rep[ids].mean():.3f} (p={mcn(eh.rep[ids], eq.rep[ids]):.3f})  "
          f"clean {ch.acc[cid].mean():.3f} vs {cq.acc[cid].mean():.3f} (p={mcn(ch.acc[cid], cq.acc[cid]):.3f})  "
          f"agree(err) {(eh.n[ids] == eq.n[ids]).mean():.3f}")

print("\nablation (default / symbol_game / variants): clean, faithful, repair")
VL = ["glm_4_6v", "glm_4_6v_flash", "qwen3_vl_8b", "olmocr_2_7b", "qwen3_vl_30b_a3b", "qwen3_vl_2b"]
VARS = ["", "symbol_game", "diplomatic", "sg_no_examples", "sg_nonword_examples", "sg_framing_only", "sg_rules_only", "generic_nonword_hint"]
out = []
for s in VL:
    base_c, base_e = score(P / f"{s}.csv", s)
    for v in VARS:
        f = P / (f"{s}.csv" if not v else f"{s}__{v}.csv")
        if not f.exists(): continue
        c, e = score(f, s)
        if len(e) < 997 or len(c) < 997: continue
        out.append({"system": s, "variant": v or "default", "clean": c.acc.mean(), "faithful": e.faith.mean(), "repair": e.rep.mean(),
                    "p_faith": mcn(e.faith, base_e.faith[e.index]) if v else np.nan,
                    "p_rep": mcn(e.rep, base_e.rep[e.index]) if v else np.nan,
                    "p_clean": mcn(c.acc, base_c.acc[c.index]) if v else np.nan})
o = pd.DataFrame(out)
o.to_csv("results/revision/ablation_quick.csv", index=False)
pd.set_option("display.width", 200)
for k in ["clean", "faithful", "repair"]:
    print(f"\n{k}"); print((o.pivot(index="system", columns="variant", values=k) * 100).round(1)[[c for c in ["default"] + VARS[1:] if c in o.variant.unique()]].to_string())
for k in ["p_faith", "p_rep", "p_clean"]:
    print(f"\n{k}"); print(o.pivot(index="system", columns="variant", values=k).drop(columns="default", errors="ignore").map(lambda x: f"{x:.1e}").to_string())
