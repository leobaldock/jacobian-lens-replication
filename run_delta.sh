#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_ENABLE_MPS_FALLBACK=1
for K in llama-1b 0.8B g3-1b 2.3B; do
  echo "=== DELTA $K ==="
  uv run python ignition_delta.py $K || echo "=== $K DELTA FAILED ==="
done
echo "=== ALL DELTA DONE ==="
