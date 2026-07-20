#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_ENABLE_MPS_FALLBACK=1
for K in 0.8B llama-1b 2.3B; do
  echo "=== TIER2 STARTING $K ==="
  uv run python ignition_tier2.py $K || echo "=== TIER2 $K FAILED ==="
done
echo "=== TIER2 ALL DONE ==="
