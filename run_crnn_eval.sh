#!/bin/zsh
# Run the three CRNN-CTC systems (crnn.py) on the main dataset, the splicing
# controls and the isolated glyphs. Usage: ./run_crnn_eval.sh (repo root)
set -e
cd "$(dirname "$0")"
for s in crnn_greedy crnn_lexicon crnn_lexicon_lm; do
  .venv/bin/python evaluate.py --system $s
  .venv/bin/python evaluate.py --system $s --dataset-dir dataset/controls \
      --conditions identity,self --results-dir results/predictions_controls
  .venv/bin/python evaluate.py --system $s --dataset-dir dataset/glyphs --task letter \
      --conditions glyph_new,glyph_orig --results-dir results/predictions_glyphs
done
echo "CRNN EVAL DONE"
