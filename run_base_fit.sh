#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "=== [1/2] direct-HTTP download base-Gemma (bypass Xet, resumable) ==="
uv run python download_gemma_base_direct.py || { echo "=== DOWNLOAD FAILED ==="; exit 1; }
echo "=== [2/2] STARTING base-Gemma lens fit (200 prompts, local dir, offline) ==="
MODEL_DIR="$(pwd)/models/gemma-4-E2B-base" uv run python fit_gemma4_base.py 200 && echo "=== BASE FIT DONE ===" || echo "=== BASE FIT FAILED ==="
