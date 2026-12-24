#!/bin/zsh
export PATH=/opt/homebrew/bin:$PATH
cd "$(dirname "$0")"
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download(\"mlx-community/GLM-4.6V-6bit\")"
.venv/bin/python evaluate.py --system glm_4_6v_6bit
echo "GLM6 DONE"
