#!/bin/zsh
# Build the splicing-artefact controls and run every system on them.
# Usage: ./run_controls.sh   (from the repo root; ~40 min generation + ~1 h evaluation)
set -e
cd "$(dirname "$0")"
.venv/bin/python generate_controls.py
.venv/bin/python evaluate.py --system all --dataset-dir dataset/controls \
    --conditions identity,self --results-dir results/predictions_controls
echo "CONTROLS DONE"
