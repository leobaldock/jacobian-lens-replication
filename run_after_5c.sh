#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "waiting for 5c to finish..."
while pgrep -f "base_vs_it_contents.py" >/dev/null 2>&1; do sleep 60; done
echo "=== 5c done; rerunning full Qwen-8B ignition ==="
uv run python ignition_scale.py 8B && uv run python ignition_scale_curve.py
echo "=== 8B + curve DONE ==="
