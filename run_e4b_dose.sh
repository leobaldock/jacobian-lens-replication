#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "=== [1] direct download gemma-4-E4B (~16GB) ==="
uv run python download_direct.py unsloth/gemma-4-E4B models/gemma-4-E4B || { echo "=== E4B DOWNLOAD FAILED ==="; exit 1; }
echo "=== [2] fit gemma-4-E4B (40 prompts, dim_batch=2; PRE-REGISTERED dead-zone onset L24 of 42, depth 0.57) ==="
FIT_DIMBATCH=2 uv run python fit_small.py models/gemma-4-E4B g4-e4b 40 || { echo "=== E4B FIT FAILED ==="; exit 1; }
echo "=== [3] geometry g4-e4b ==="
uv run python geometry_small.py models/gemma-4-E4B out/g4-e4b.jlens.pt out/geometry_g4-e4b.json
echo "=== KV-DOSE E4B DONE ==="
