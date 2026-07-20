#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "waiting for reduced 8B to finish..."
while pgrep -f "ignition_scale.py 8B" >/dev/null 2>&1; do sleep 60; done
echo "=== 8B done; assembling 5-point curve ==="
uv run python ignition_scale_curve.py
echo "=== STARTING 6a: PLE-blend ignition control ==="
uv run python ignition_ple.py && echo "=== 6A DONE ===" || echo "=== 6A FAILED ==="
