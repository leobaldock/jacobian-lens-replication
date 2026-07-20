#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_ENABLE_MPS_FALLBACK=1
for SZ in 2.3B 0.8B 1.7B 4B 8B; do
  echo "=== STARTING $SZ ==="
  uv run python ignition_scale.py $SZ || echo "=== $SZ FAILED ==="
done
echo "=== ALL IGNITION-SCALE DONE ==="
