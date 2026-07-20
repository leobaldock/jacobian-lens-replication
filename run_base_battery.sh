#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_ENABLE_MPS_FALLBACK=1
export HF_HUB_OFFLINE=1
echo "=== [A] base-Gemma geometry (dead zone + cos) ==="
uv run python base_vs_it_geometry.py || echo "GEOMETRY FAILED"
echo "=== [B] base-Gemma ignition width ==="
uv run python ignition_scale.py 2.3B-base || echo "IGNITION FAILED"
echo "=== BASE BATTERY DONE ==="
