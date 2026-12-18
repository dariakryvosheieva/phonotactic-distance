#!/bin/bash
# Extract HuBERT units, train the English next-unit model, score test splits.
# Writes data/units/hubert-layer6-k100/, not the wav2vec2 product-code files.
set -euo pipefail
cd /orcd/scratch/orcd/001/daria_k/24.981/phonotactic-distance
source .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export PYTHONUNBUFFERED=1
python -u extract_units.py
python -u train_units.py
python -u score_units.py
