#!/bin/zsh
# Visual-legibility control: isolate each inserted glyph and the letter it
# replaced, then ask every system to read the single letter.
# Usage: ./run_glyphs.sh   (from the repo root)
set -e
export PATH=/opt/homebrew/bin:$PATH   # tesseract, when run over a non-login shell
cd "$(dirname "$0")"
.venv/bin/python extract_glyphs.py
.venv/bin/python evaluate.py --system all --dataset-dir dataset/glyphs --task letter \
    --conditions glyph_new,glyph_orig --results-dir results/predictions_glyphs
echo "GLYPHS DONE"
