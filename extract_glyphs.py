"""Cut the spliced glyph, and the letter it replaced, out of every dataset pair.

Visual-legibility control: can a system read the inserted letter when it is
shown on its own, with no word around it? If a system reads the glyph
correctly in isolation but still returns the original word for the corrupted
image, the repair cannot be blamed on an illegible glyph.

No glyph bank is needed. generate_dataset.splice_glyph rebuilds the corrupted
word as [left part of the clean word][new slot][right part of the clean word],
so the columns shared with the clean image from the left and from the right
delimit the new slot. The same span in the clean image holds the original
letter. Each glyph is cropped to its ink and given a white border of half its
height (min. 8 px) so it is not flush with the image edge.

    python extract_glyphs.py        # dataset/ -> dataset/glyphs/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from generate_dataset import binarize, tight_crop


def shared_prefix_suffix(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """Number of identical leading and trailing columns of two same-height images."""
    n = min(a.shape[1], b.shape[1])
    left = 0
    while left < n and np.array_equal(a[:, left], b[:, left]):
        left += 1
    right = 0
    while right < n - left and np.array_equal(a[:, -1 - right], b[:, -1 - right]):
        right += 1
    return left, right


def isolate(img: Image.Image, x0: int, x1: int) -> Image.Image | None:
    span = img.crop((x0, 0, x1, img.height))
    if span.width < 1:
        return None
    glyph, _ = tight_crop(span, binarize(span))
    if glyph is None:
        return None
    border = max(8, round(glyph.height * 0.5))
    canvas = Image.new(glyph.mode, (glyph.width + 2 * border, glyph.height + 2 * border), 255)
    canvas.paste(glyph, (border, border))
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    a = ap.parse_args()

    meta = pd.read_csv(a.dataset_dir / "metadata.csv", dtype={"id": str})
    out_dir = a.dataset_dir / "glyphs"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows, problems = [], []
    for r in meta.itertuples(index=False):
        clean = Image.open(a.dataset_dir / r.clean_image)
        error = Image.open(a.dataset_dir / r.error_image)
        ca, ea = np.asarray(clean), np.asarray(error)
        if ca.shape[0] != ea.shape[0]:
            problems.append((r.id, "height differs"))
            continue
        left, right = shared_prefix_suffix(ca, ea)
        new_g = isolate(error, left, error.width - right)
        orig_g = isolate(clean, left, clean.width - right)
        if new_g is None or orig_g is None:
            problems.append((r.id, "no ink in slot"))
            continue
        new_p = img_dir / f"{r.id}_glyph_new.png"
        orig_p = img_dir / f"{r.id}_glyph_orig.png"
        new_g.save(new_p)
        orig_g.save(orig_p)
        rows.append({
            "id": r.id, "writer_id": r.writer_id, "word": r.word, "error_word": r.error_word,
            "letter_index": r.letter_index, "original_letter": r.original_letter,
            "new_letter": r.new_letter,
            "slot_x0": left, "slot_x1_error": error.width - right, "slot_x1_clean": clean.width - right,
            "glyph_new_image": str(new_p.relative_to(out_dir)),
            "glyph_orig_image": str(orig_p.relative_to(out_dir)),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metadata.csv", index=False)
    print(f"{len(df)} of {len(meta)} pairs isolated; {len(problems)} problems")
    for p in problems[:20]:
        print("  ", *p)
    print(f"Wrote {out_dir}/")


if __name__ == "__main__":
    main()
