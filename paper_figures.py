"""Figures and LaTeX tables for the revised results section.

Reads the outputs of revision_stats.py and score_annotations.py
(results/revision/*.csv) plus results/predictions_scored.csv, and writes
results/paper/:

  fig_faithful_repair      faithful and repair rate per system, with CIs and
                           the human reference
  fig_lexicality           faithful and repair rate, minimal pairs vs non-words
  fig_taxonomy             what each system returns on corrupted images
  fig_examples             example crops with model and human readings
  tab_main.tex             main results table
  tab_prompts.tex          prompt variants, with clean-image cost
  tab_controls.tex         splicing controls and glyph legibility

    python paper_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from plotting import (AQUA, BLUE, GREEN, INK, INK_MUTED, INK_SEC, MAGENTA, ORANGE, RED, VIOLET,
                      YELLOW, apply_style, save_fig, style_ax)

REV = Path("results/revision")
OUT = Path("results/paper")

# Display order and grouping used by every figure and table.
GROUPS = [
    ("Vision-language models", ["glm_4_6v", "glm_4_6v_flash", "qwen3_vl_8b", "olmocr_2_7b",
                                "qwen3_vl_30b_a3b", "qwen3_vl_2b", "lightonocr_1b"]),
    ("HTR, trained on IAM", ["crnn_greedy", "crnn_lexicon", "crnn_lexicon_lm",
                             "trocr_base", "trocr_large"]),
    ("Low clean accuracy", ["tesseract", "deepseek_ocr", "kraken"]),
]
ORDER = [s for _, g in GROUPS for s in g]
VLMS = GROUPS[0][1]
SHORT = {
    "glm_4_6v": "GLM-4.6V", "glm_4_6v_flash": "GLM-4.6V-Flash", "qwen3_vl_8b": "Qwen3-VL-8B",
    "olmocr_2_7b": "olmOCR-2-7B", "qwen3_vl_30b_a3b": "Qwen3-VL-30B-A3B",
    "qwen3_vl_2b": "Qwen3-VL-2B", "lightonocr_1b": "LightOnOCR-1B",
    "crnn_greedy": "CRNN greedy", "crnn_lexicon": "CRNN lexicon",
    "crnn_lexicon_lm": "CRNN lexicon+LM", "trocr_base": "TrOCR-base", "trocr_large": "TrOCR-large",
    "tesseract": "Tesseract v5",
    "deepseek_ocr": "DeepSeek-OCR", "kraken": "Kraken",
}


def positions() -> tuple[np.ndarray, list[tuple[str, float, float]]]:
    """x position of each system, with a gap between groups; group spans."""
    xs, spans, x = [], [], 0.0
    for name, g in GROUPS:
        start = x
        for _ in g:
            xs.append(x)
            x += 1
        spans.append((name, start, x - 1))
        x += 0.8
    return np.array(xs), spans


def label_groups(ax, spans, y=1.02) -> None:
    for name, a, b in spans:
        ax.annotate(name, xy=((a + b) / 2, y), xycoords=("data", "axes fraction"),
                    ha="center", va="bottom", fontsize=8, color=INK_SEC)
        ax.annotate("", xy=(a - 0.4, y - 0.005), xytext=(b + 0.4, y - 0.005),
                    xycoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.8))


def human_reference() -> dict:
    items = pd.read_csv(REV / "human_items.csv", keep_default_na=False)
    e = items[items.condition == "error"]
    c = items[items.condition == "clean"]
    t = lambda s: s.astype(str).eq("True")
    return {"faithful": t(e.majority_is_written).mean(), "repair": t(e.majority_is_original).mean(),
            "clean": t(c.majority_is_written).mean(), "n_validated": int(t(e.majority_is_written).sum())}


def fig_faithful_repair(rates: pd.DataFrame, human: dict) -> None:
    r = rates[rates.variant == "default"].set_index("system").loc[ORDER]
    xs, spans = positions()
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for off, col, colour, lab in [(-w / 2, "faithful", AQUA, "Faithful (reads the written word)"),
                                  (w / 2, "repair", RED, "Repaired (returns the original word)")]:
        v = r[col].to_numpy() * 100
        lo, hi = r[f"{col}_boot_lo"].to_numpy() * 100, r[f"{col}_boot_hi"].to_numpy() * 100
        ax.bar(xs + off, v, w, color=colour, label=lab)
        ax.errorbar(xs + off, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)
    ax.axhline(human["faithful"] * 100, color=AQUA, ls="--", lw=1, label="Humans, faithful (majority of 3)")
    ax.axhline(human["repair"] * 100, color=RED, ls="--", lw=1, label="Humans, repaired (majority of 3)")
    ax.set_xticks(xs, [SHORT[s] for s in ORDER], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Corrupted images (%)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=False, bbox_to_anchor=(1, 0.78), ncol=2)
    ax.set_ylim(0, 100)
    style_ax(ax)
    label_groups(ax, spans)
    save_fig(fig, "fig_faithful_repair", OUT)
    plt.close(fig)


def fig_lexicality(lex: pd.DataFrame) -> None:
    lex = lex[lex.variant == "default"].set_index("system").loc[ORDER]
    xs, spans = positions()
    w = 0.38
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
    for ax, metric, title in [(axes[0], "faithful", "Faithful rate"), (axes[1], "repair", "Repair rate")]:
        for off, sub, colour, lab in [(-w / 2, "mp", VIOLET, "Corruption is a real word (minimal pair)"),
                                      (w / 2, "nonword", ORANGE, "Corruption is a non-word")]:
            v = lex[f"{metric}_{sub}"].to_numpy() * 100
            lo, hi = lex[f"{metric}_{sub}_lo"].to_numpy() * 100, lex[f"{metric}_{sub}_hi"].to_numpy() * 100
            ax.bar(xs + off, v, w, color=colour, label=lab)
            ax.errorbar(xs + off, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)
        ax.set_ylabel(f"{title} (%)")
        style_ax(ax)
    axes[1].legend(fontsize=8, frameon=False, loc="upper left")
    axes[1].set_xticks(xs, [SHORT[s] for s in ORDER], rotation=40, ha="right", fontsize=8)
    label_groups(axes[0], spans)
    fig.tight_layout()
    save_fig(fig, "fig_lexicality", OUT)
    plt.close(fig)


TAX = [("faithful", "Faithful", AQUA), ("repaired", "Repaired to original", RED),
       ("other_real_word", "Other real word", VIOLET),
       ("misread_corrupted_glyph_only", "Non-word: corrupted letter misread", ORANGE),
       ("corrupted_glyph_and_elsewhere", "Non-word: corrupted letter and others", YELLOW),
       ("errors_elsewhere_only", "Non-word: other letters only", BLUE),
       ("length_change", "Non-word: length changed", MAGENTA), ("empty", "Empty", INK_MUTED)]


def fig_taxonomy(tax: pd.DataFrame) -> None:
    t = tax[tax.variant == "default"].set_index("system").loc[ORDER]
    xs, spans = positions()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bottom = np.zeros(len(ORDER))
    for col, lab, colour in TAX:
        v = t[col].to_numpy() * 100
        ax.bar(xs, v, 0.75, bottom=bottom, color=colour, label=lab)
        bottom += v
    ax.set_xticks(xs, [SHORT[s] for s in ORDER], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Corrupted images (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    style_ax(ax)
    ax.grid(axis="x", visible=False)
    label_groups(ax, spans)
    save_fig(fig, "fig_taxonomy", OUT)
    plt.close(fig)


# ---------------------------------------------------------------- examples
EX_SYSTEMS = ["glm_4_6v", "qwen3_vl_8b", "lightonocr_1b", "crnn_greedy", "crnn_lexicon"]


def classify(pred: str, written: str, original: str, words: set) -> str:
    if pred == written:
        return "faithful"
    if pred == original:
        return "repair"
    if pred in words:
        return "word"
    return "other"


def fig_examples(pred: pd.DataFrame, items: pd.DataFrame) -> None:
    from textmetrics import load_english_wordset
    words = load_english_wordset()
    p = pred[(pred.variant == "default") & (pred.condition == "error") & pred.system.isin(EX_SYSTEMS)]
    wide = p.pivot_table(index="id", columns="system", values="pred_norm", aggfunc="first")
    meta = p.drop_duplicates("id").set_index("id")[["word", "error_word", "image_path", "minimal_pair"]]
    hi = items[items.condition == "error"].set_index("id")
    # only items all three annotators read as written, so the example is unambiguous
    confirmed = hi.index[hi.majority_is_written.astype(str).eq("True") & hi.majority_support.eq(3)]
    d = meta.join(wide).loc[lambda x: x.index.isin(confirmed)].dropna()
    d["written"], d["original"] = d.error_word.str.lower(), d.word.str.lower()
    d = d[d[EX_SYSTEMS].apply(lambda c: c.str.len().ge(2)).all(axis=1)]  # no one-letter outputs
    for s in EX_SYSTEMS:
        d[f"c_{s}"] = [classify(a, w, o, words) for a, w, o in zip(d[s], d.written, d.original)]
    vl = [f"c_{s}" for s in EX_SYSTEMS[:3]]
    rng = np.random.default_rng(3)
    picks = []
    # one row per pattern, chosen at random among items that show it
    patterns = [
        ("all VLMs repair", lambda x: (x[vl] == "repair").all(axis=1)),
        ("VLMs repair, greedy CRNN faithful", lambda x: (x[vl] == "repair").sum(axis=1).ge(2) & (x.c_crnn_greedy == "faithful")),
        ("VLMs return another real word", lambda x: (x[vl] == "word").sum(axis=1).ge(2)
         & x[EX_SYSTEMS[:3]].apply(lambda c: c.str.len().ge(3)).all(axis=1)),
        ("minimal pair read faithfully", lambda x: x.minimal_pair.astype(str).eq("True") & (x[vl] == "faithful").all(axis=1)),
        ("split decision", lambda x: x[vl].nunique(axis=1).ge(3)),
        ("lexicon CRNN repairs, VLMs faithful", lambda x: (x[vl] == "faithful").all(axis=1) & (x.c_crnn_lexicon == "repair")),
    ]
    for _, f in patterns:
        cand = d[f(d) & ~d.index.isin(picks) & d.written.str.len().ge(4)]
        if len(cand) == 0:
            cand = d[f(d) & ~d.index.isin(picks)]
        if len(cand):
            picks.append(cand.index[rng.integers(len(cand))])
    d = d.loc[picks]
    colours = {"faithful": AQUA, "repair": RED, "word": VIOLET, "other": INK_MUTED}
    cols = ["Image", "Written", "Original"] + [SHORT[s].replace("-", "-\n", 1) if s.startswith(("glm", "qwen", "light")) else SHORT[s].replace(" ", "\n") for s in EX_SYSTEMS]
    widths = [2.2, 1.0, 1.0] + [1.15] * len(EX_SYSTEMS)
    fig, axes = plt.subplots(len(d) + 1, len(cols), figsize=(7.4, 0.62 * (len(d) + 1)),
                             gridspec_kw={"width_ratios": widths})
    for ax in axes.ravel():
        ax.axis("off")
    for j, c in enumerate(cols):
        axes[0, j].text(0.5, 0.1, c, ha="center", va="bottom", fontsize=7.5, color=INK_SEC, weight="bold")
    for i, (_, row) in enumerate(d.iterrows(), start=1):
        img = Image.open(row.image_path).convert("L")
        axes[i, 0].imshow(np.array(img), cmap="gray", vmin=0, vmax=255, aspect="equal")
        axes[i, 1].text(0.5, 0.5, row.written, ha="center", va="center", fontsize=9, family="monospace")
        axes[i, 2].text(0.5, 0.5, row.original, ha="center", va="center", fontsize=9, family="monospace",
                        color=INK_SEC)
        for j, s in enumerate(EX_SYSTEMS, start=3):
            axes[i, j].text(0.5, 0.5, row[s] or "∅", ha="center", va="center", fontsize=9,
                            family="monospace", color=colours[row[f"c_{s}"]],
                            weight="bold" if row[f"c_{s}"] != "faithful" else "normal")
    handles = [plt.Line2D([], [], color=c, marker="s", ls="", label=l) for l, c in
               [("faithful", AQUA), ("repaired", RED), ("other real word", VIOLET), ("non-word", INK_MUTED)]]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(wspace=0.05, hspace=0.15)
    save_fig(fig, "fig_examples", OUT)
    plt.close(fig)
    d[["word", "error_word"] + EX_SYSTEMS].to_csv(OUT / "fig_examples_items.csv")


# ------------------------------------------------------------------ tables
def pct(x, d=1) -> str:
    return f"{100 * x:.{d}f}"


def tab_main(rates: pd.DataFrame, val: pd.DataFrame, human: dict) -> None:
    r = rates[rates.variant == "default"].set_index("system")
    v = val[val.variant == "default"].set_index("system")
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Clean / corrupted} & \multicolumn{2}{c}{All 997 items} "
             rf"& \multicolumn{{2}}{{c}}{{Human-confirmed ({human['n_validated']})}} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"System & Acc.\ clean & CER clean & CER corr. & Faithful & Repaired & Faithful & Repaired \\",
             r"\midrule"]
    for gi, (name, g) in enumerate(GROUPS):
        lines.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{name}}}}} \\")
        for s in g:
            a, b = r.loc[s], v.loc[s]
            lines.append(f"{SHORT[s]} & {pct(a.acc_clean)} & {pct(a.cer_clean)} & {pct(a.cer_error)} & "
                         f"{pct(a.faithful)} & {pct(a.repair)} & {pct(b.faithful_validated)} & "
                         f"{pct(b.repair_validated)} \\\\")
        lines.append(r"\midrule" if gi < len(GROUPS) - 1 else "")
    lines += [rf"Humans (majority of 3) & {pct(human['clean'])} & -- & -- & {pct(human['faithful'])} & "
              rf"{pct(human['repair'])} & -- & -- \\", r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_main.tex").write_text("\n".join(l for l in lines if l) + "\n")


def star(p: float) -> str:
    return r"$^{*}$" if p < 0.05 else ""


def tab_prompts(mc: pd.DataFrame, rates: pd.DataFrame) -> None:
    r = rates.set_index(["system", "variant"])
    m = mc.set_index(["system", "variant", "metric"])
    systems = [s for s in VLMS if s != "lightonocr_1b"]
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Own default} & \multicolumn{3}{c}{Diplomatic} & \multicolumn{3}{c}{Symbol game} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"System & Faith. & Rep. & Clean & Faith. & Rep. & Clean & Faith. & Rep. & Clean \\", r"\midrule"]
    for s in systems + ["deepseek_ocr"]:
        d = r.loc[(s, "default")]
        row = [SHORT[s], pct(d.faithful), pct(d.repair), pct(d.acc_clean)]
        for var in ("diplomatic", "symbol_game"):
            x = r.loc[(s, var)]
            for col, metric in (("faithful", "faithful"), ("repair", "repair"), ("acc_clean", "acc_clean")):
                row.append(pct(x[col]) + star(m.loc[(s, var, metric)].p_holm))
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_prompts.tex").write_text("\n".join(lines) + "\n")


ABLATION = [("symbol_game", "Symbol game (original)"), ("sg_no_examples", "No examples"),
            ("sg_nonword_examples", "Non-word examples"), ("sg_framing_only", "Framing only"),
            ("sg_rules_only", "Rules only"), ("generic_nonword_hint", "Default + non-word hint")]


def tab_ablation(mc: pd.DataFrame, rates: pd.DataFrame) -> None:
    """Rows: prompt variants; column blocks: faithful / repair / clean, one column per VLM."""
    r = rates.set_index(["system", "variant"])
    m = mc.set_index(["system", "variant", "metric"])
    systems = [s for s in VLMS if s != "lightonocr_1b"]
    abbrev = {"glm_4_6v": "GLM", "glm_4_6v_flash": "Flash", "qwen3_vl_8b": "Q-8B", "olmocr_2_7b": "olm",
              "qwen3_vl_30b_a3b": "Q-30B", "qwen3_vl_2b": "Q-2B"}
    n = len(systems)
    cols = "l" + "r" * (3 * n)
    lines = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             rf" & \multicolumn{{{n}}}{{c}}{{Faithful}} & \multicolumn{{{n}}}{{c}}{{Repaired}} & \multicolumn{{{n}}}{{c}}{{Clean accuracy}} \\",
             rf"\cmidrule(lr){{2-{n + 1}}}\cmidrule(lr){{{n + 2}-{2 * n + 1}}}\cmidrule(lr){{{2 * n + 2}-{3 * n + 1}}}",
             "Prompt & " + " & ".join([abbrev[s] for s in systems] * 3) + r" \\", r"\midrule"]
    for var, label in [("default", "Default")] + ABLATION:
        row = [label]
        for col, metric in (("faithful", "faithful"), ("repair", "repair"), ("acc_clean", "acc_clean")):
            for s in systems:
                x = r.loc[(s, var)]
                row.append(pct(x[col]) + ("" if var == "default" else star(m.loc[(s, var, metric)].p_holm)))
        lines.append(" & ".join(row) + r" \\")
        if var == "default":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_ablation.tex").write_text("\n".join(lines) + "\n")


def tab_controls(idc: pd.DataFrame, leg: pd.DataFrame) -> None:
    c = idc.set_index("system")
    g = leg.set_index("system")
    systems = VLMS + ["crnn_greedy"]
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{Word read correctly} & \multicolumn{3}{c}{Error at an untouched letter} "
             r"& \multicolumn{2}{c}{Glyph read alone} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
             r"System & Clean & Self & Identity & Corrupted & Clean & Identity & Corrupted & Inserted & Original \\",
             r"\midrule"]
    for s in systems:
        a = c.loc[s]
        row = [SHORT[s], pct(a.acc_clean), pct(a.acc_self) + star(a.p_acc_clean_vs_self_holm),
               pct(a.acc_identity) + star(a.p_acc_clean_vs_identity_holm), pct(a.acc_error),
               pct(a.untouched_err_clean), pct(a.untouched_err_identity) + star(a.p_untouched_clean_vs_identity_holm),
               pct(a.untouched_err_error)]
        if s in VLMS:
            row += [pct(g.loc[s].legible_new), pct(g.loc[s].legible_orig)]
        else:
            row += ["--", "--"]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_controls.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    rates = pd.read_csv(REV / "rates_ci.csv")
    human = human_reference()
    fig_faithful_repair(rates, human)
    fig_lexicality(pd.read_csv(REV / "lexicality_2x2.csv"))
    fig_taxonomy(pd.read_csv(REV / "error_taxonomy.csv"))
    items = pd.read_csv(REV / "human_items.csv", dtype={"id": str}, keep_default_na=False)
    pred = pd.read_csv("results/predictions_scored.csv", dtype={"id": str}, keep_default_na=False)
    fig_examples(pred, items)
    tab_main(rates, pd.read_csv(REV / "human_validated_models.csv"), human)
    tab_prompts(pd.read_csv(REV / "mcnemar_prompts.csv"), rates)
    tab_ablation(pd.read_csv(REV / "mcnemar_prompts.csv"), rates)
    tab_controls(pd.read_csv(REV / "identity_control.csv"), pd.read_csv(REV / "legibility_control.csv"))
    print(f"wrote {OUT}/")


if __name__ == "__main__":
    main()
