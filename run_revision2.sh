#!/bin/zsh
# Second round of revision runs (Reviewer 2, detailed comments):
#   1. TrOCR base and large as handwriting-specific baselines
#   2. quantisation check: higher-precision versions of the quantised VLMs
#   3. prompt ablation of the symbol-game prompt (systems.ABLATION_VARIANTS)
# Usage: ./run_revision2.sh   (from the repo root)
export PATH=/opt/homebrew/bin:$PATH
cd "$(dirname "$0")"
PY=.venv/bin/python
VLMS=(glm_4_6v glm_4_6v_flash qwen3_vl_8b olmocr_2_7b qwen3_vl_30b_a3b qwen3_vl_2b)

# fetch the large checkpoints while the GPU is busy
$PY -c "
from huggingface_hub import snapshot_download
for m in ['mlx-community/GLM-4.6V-Flash-bf16', 'mlx-community/Qwen3-VL-30B-A3B-Instruct-bf16',
          'mlx-community/GLM-4.6V-6bit']:
    snapshot_download(m); print('downloaded', m, flush=True)
" > results/revision2_download.log 2>&1 &

for s in trocr_base trocr_large; do $PY evaluate.py --system $s; done
wait  # downloads
for s in glm_4_6v_flash_bf16 qwen3_vl_30b_a3b_bf16; do $PY evaluate.py --system $s; done
for v in $($PY -c "from systems import ABLATION_VARIANTS; print(' '.join(ABLATION_VARIANTS))"); do
  for s in $VLMS; do $PY evaluate.py --system $s --prompt-variant $v; done
done
$PY evaluate.py --system glm_4_6v_6bit
echo "REVISION2 DONE"
