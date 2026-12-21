"""Build blind transcription packages for the human validation of the benchmark.

Each annotator receives a self-contained folder (and a .zip of it): an offline
index.html annotation page plus the images. They open the page in a browser,
type what is written, and send back the CSV that its Export button downloads.
Nothing needs a server; answers are kept in the browser between sessions.

The package holds every corrupted image (or a stratified sample with
--n-error) and --n-clean clean images as fillers. Images are renamed to random
tokens (the dataset file names say "clean"/"error"), and every annotator gets
a different order. The token -> item key stays in results/annotation/key.csv
and is not part of any package.

    python make_annotation_packages.py --annotators A1,A2,A3
    # ... send results/annotation/packages/<annotator>.zip to each annotator,
    # put the returned CSVs in results/annotation/returned/, then:
    python score_annotations.py
"""

from __future__ import annotations

import argparse
import json
import random
import secrets
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

TEMPLATE = Path(__file__).parent / "annotation_template.html"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotators", required=True, help="comma-separated annotator labels, e.g. A1,A2,A3")
    ap.add_argument("--n-error", type=int, default=None, help="corrupted images to include (default: all)")
    ap.add_argument("--n-clean", type=int, default=200, help="clean filler images to include")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    ap.add_argument("--out", type=Path, default=Path("results/annotation"))
    a = ap.parse_args()

    annotators = [x.strip() for x in a.annotators.split(",") if x.strip()]
    if len(set(annotators)) != len(annotators):
        raise SystemExit("annotator labels must be unique")
    pkg_root = a.out / "packages"
    if pkg_root.exists() and any(pkg_root.iterdir()):
        raise SystemExit(f"{pkg_root} already has packages; move them away first so that a sent "
                         f"package is never silently replaced by one with different tokens")

    rng = random.Random(a.seed)
    meta = pd.read_csv(a.dataset_dir / "metadata.csv", dtype={"id": str})

    if a.n_error is None or a.n_error >= len(meta):
        err = meta
    else:  # stratified by writer so every writer stays represented
        frac = a.n_error / len(meta)
        err = (meta.groupby("writer_id", group_keys=False)
               .apply(lambda g: g.sample(max(1, round(len(g) * frac)), random_state=a.seed)))
    clean = meta.sample(min(a.n_clean, len(meta)), random_state=a.seed + 1)

    key_rows = []
    for r in err.itertuples(index=False):
        key_rows.append({"id": r.id, "condition": "error", "image": r.error_image,
                         "gt_written": r.error_word, "word": r.word, "error_word": r.error_word})
    for r in clean.itertuples(index=False):
        key_rows.append({"id": r.id, "condition": "clean", "image": r.clean_image,
                         "gt_written": r.word, "word": r.word, "error_word": r.error_word})
    used = set()
    for row in key_rows:
        tok = secrets.token_hex(5)
        while tok in used:
            tok = secrets.token_hex(5)
        used.add(tok)
        row["token"] = tok
    key = pd.DataFrame(key_rows)
    a.out.mkdir(parents=True, exist_ok=True)
    key.to_csv(a.out / "key.csv", index=False)

    template = TEMPLATE.read_text()
    for ann in annotators:
        pdir = pkg_root / ann
        idir = pdir / "images"
        idir.mkdir(parents=True)
        order = list(range(len(key)))
        rng.shuffle(order)
        items = []
        for i in order:
            row = key.iloc[i]
            # re-encode: drops any PNG text chunks and gives a neutral file name
            Image.open(a.dataset_dir / row["image"]).save(idir / f"{row['token']}.png")
            items.append({"token": row["token"], "file": f"{row['token']}.png"})
        package = {"package_id": secrets.token_hex(4), "annotator": ann, "items": items}
        html = template.replace("/*PACKAGE_JSON*/null", json.dumps(package))
        (pdir / "index.html").write_text(html)
        (pdir / "README.txt").write_text(
            "Open index.html in a web browser (Chrome, Firefox, Safari or Edge) and follow the\n"
            "instructions on the page. Use the same computer and browser each time: your answers\n"
            "are stored in that browser. When you are done, press Export and send back the file\n"
            "it downloads (annotations_<you>_<id>.csv).\n")
        shutil.make_archive(str(pkg_root / ann), "zip", root_dir=pkg_root, base_dir=ann)
        print(f"{ann}: {len(items)} images -> {pdir}/ and {pkg_root / ann}.zip")

    print(f"{(key.condition == 'error').sum()} corrupted + {(key.condition == 'clean').sum()} clean images; "
          f"key in {a.out / 'key.csv'} (keep it out of the packages)")


if __name__ == "__main__":
    main()
