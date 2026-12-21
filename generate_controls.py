"""Build the splicing-artefact control images for the writing-error dataset.

For every pair in dataset/, this writes two control versions of the word,
spliced at the *same* letter position as the corruption and with the same
geometry (generate_dataset.splice_glyph), but without changing the word:

  identity  the letter is replaced by a *different handwritten instance of the
            same letter* by the same writer (same preferences as the corruption:
            matching case, then a natural height within [0.6x, 1.6x]).
  self      the letter's own glyph is cut out and spliced back. This isolates
            the slot rebuild itself (the added margins), with no change of ink.

The ground truth of both images is the original word. Comparing a system's
output on clean, self, identity and corrupted images separates the cost of
the splicing procedure from the effect of the substituted letter.

The glyph banks are not stored, so this script replays generate_dataset.py
with the same configuration and seed, checks that every replayed clean and
corrupted image is pixel-identical to the existing dataset, and only then
writes the controls. It takes as long as dataset generation (~40 min of TrOCR).

    python generate_controls.py            # dataset/ -> dataset/controls/
"""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import pandas as pd
from PIL import Image

import generate_dataset as gd

CONTROLS_SEED_OFFSET = 1  # control picks use their own stream; the replay must not be perturbed


def pixel_sha256(img: Image.Image) -> str:
    h = hashlib.sha256(f"{img.mode}:{img.width}x{img.height}:".encode())
    h.update(img.tobytes())
    return h.hexdigest()


def same_pixels(a: Image.Image, b: Image.Image) -> bool:
    return a.size == b.size and a.mode == b.mode and a.tobytes() == b.tobytes()


def pick_identity(bank, writer_id: str, orig_char: str, box_h: int,
                  own_glyph: Image.Image, rng: random.Random):
    """Another instance of the same letter, mirroring pick_replacement's preferences."""
    letter = orig_char.lower()
    case = "upper" if orig_char.isupper() else "lower"
    cases = bank[writer_id][letter]

    def candidates(keys):
        return [g for k in keys for g in cases[k] if not same_pixels(g, own_glyph)]

    pools = [("case", candidates([case])), ("any_case", candidates(["upper", "lower"]))]
    for label, pool in pools:
        size_ok = [g for g in pool if 0.6 <= box_h / g.size[1] <= 1.6]
        if size_ok:
            return f"{label}+size", rng.choice(size_ok)
    for label, pool in pools:
        if pool:
            return f"{label}_any_size", rng.choice(pool)
    return "none", None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    ap.add_argument("--reference-dir", type=Path, default=Path("reference"))
    a = ap.parse_args()

    cfg = gd.Config()  # the reference dataset was built with the defaults (seed 42)
    ref_meta = pd.read_csv(a.reference_dir / "metadata.csv").set_index("id")
    ref_hash = dict(pd.read_csv(a.reference_dir / "image_sha256.csv").itertuples(index=False))

    # --- replay generate_dataset.main() up to the glyph banks ---
    rng = random.Random(cfg.seed)
    img_by_text, writer_line_texts, writer_ids_shuffled = gd.load_and_align(rng)
    validator = gd.TrOCRValidator()
    bank, writer_words, diverse_writers = gd.extract_glyph_banks(
        cfg, rng, validator, writer_ids_shuffled, writer_line_texts, img_by_text
    )

    out_dir = a.dataset_dir / "controls"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ctrl_rng = random.Random(cfg.seed + CONTROLS_SEED_OFFSET)

    # --- replay generate_dataset.generate_dataset(), consuming rng identically ---
    writer_order = list(diverse_writers)
    rng.shuffle(writer_order)
    records, mismatches, n_ok = [], [], 0
    for wid in writer_order:
        words = writer_words[wid]
        idxs = list(range(len(words)))
        rng.shuffle(idxs)
        for wi in idxs[: cfg.words_per_writer]:
            word_t, letters, clean_word = words[wi]
            result = gd.corrupt_word_image(word_t, letters, clean_word, wid, bank, rng)
            if result is None:
                continue
            corrupted, error_word, idx, orig_char, new_char = result
            n_ok += 1
            rec_id = f"{wid}_{n_ok:05d}"

            # replay check: same item, same pixels as the released dataset
            ok = rec_id in ref_meta.index
            if ok:
                r = ref_meta.loc[rec_id]
                ok = (r["word"] == clean_word and r["error_word"] == error_word
                      and int(r["letter_index"]) == idx
                      and ref_hash.get(r["clean_image"]) == pixel_sha256(word_t)
                      and ref_hash.get(r["error_image"]) == pixel_sha256(corrupted))
            if not ok:
                mismatches.append(rec_id)
                continue

            box = letters[idx][1]
            x0, y0, x1, y1 = box
            own = word_t.crop(box)

            self_img = gd.splice_glyph(word_t, box, own)
            self_path = img_dir / f"{rec_id}_self.png"
            self_img.save(self_path)

            pick, glyph = pick_identity(bank, wid, orig_char, y1 - y0, own, ctrl_rng)
            identity_path = ""
            if glyph is not None:
                ident_img = gd.splice_glyph(word_t, box, glyph)
                p = img_dir / f"{rec_id}_identity.png"
                ident_img.save(p)
                identity_path = str(p.relative_to(out_dir))

            records.append({
                "id": rec_id, "writer_id": wid, "word": clean_word,
                "letter_index": idx, "original_letter": orig_char,
                "identity_pick": pick,
                "identity_scale": (max(0.6, min((y1 - y0) / glyph.size[1], 1.6))
                                   if glyph is not None else float("nan")),
                "identity_image": identity_path,
                "self_image": str(self_path.relative_to(out_dir)),
            })

    if mismatches or n_ok != len(ref_meta):
        raise SystemExit(
            f"Replay does not match the reference dataset: {len(mismatches)} mismatching items "
            f"(first: {mismatches[:5]}), {n_ok} generated vs {len(ref_meta)} expected. "
            f"Controls would not line up with the released pairs; nothing trustworthy was written."
        )

    df = pd.DataFrame.from_records(records)
    df.to_csv(out_dir / "metadata.csv", index=False)
    hashes = [{"image": p, "sha256": pixel_sha256(Image.open(out_dir / p))}
              for p in sorted(df["self_image"].tolist() + [x for x in df["identity_image"] if x])]
    pd.DataFrame(hashes).to_csv(out_dir / "image_sha256.csv", index=False)

    print(f"Replay matched all {n_ok} reference pairs.")
    print(f"self splices: {len(df)}; identity splices: {(df.identity_image != '').sum()}")
    print(df["identity_pick"].value_counts().to_string())
    print(f"Wrote {out_dir}/")


if __name__ == "__main__":
    main()
