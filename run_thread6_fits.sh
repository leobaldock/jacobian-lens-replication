#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_ENABLE_MPS_FALLBACK=1
set -x
echo "=== [1/6] fit dense Gemma-3-1B (6b) ==="
uv run python fit_small.py unsloth/gemma-3-1b-pt g3-1b 100 || { echo "=== G3 FIT FAILED ==="; }
echo "=== [2/6] geometry g3-1b ==="
uv run python geometry_small.py unsloth/gemma-3-1b-pt out/g3-1b.jlens.pt out/geometry_g3-1b.json || echo "G3 GEO FAILED"
echo "=== [3/6] ignition g3-1b ==="
uv run python ignition_scale.py g3-1b || echo "G3 IGNITION FAILED"
echo "=== [4/6] fit Llama-3.2-1B (6c) ==="
uv run python fit_small.py unsloth/Llama-3.2-1B llama-1b 100 || { echo "=== LLAMA FIT FAILED ==="; }
echo "=== [5/6] geometry llama-1b ==="
uv run python geometry_small.py unsloth/Llama-3.2-1B out/llama-1b.jlens.pt out/geometry_llama-1b.json || echo "LLAMA GEO FAILED"
echo "=== [6/6] ignition llama-1b ==="
uv run python ignition_scale.py llama-1b || echo "LLAMA IGNITION FAILED"
echo "=== THREAD6 FITS ALL DONE ==="
