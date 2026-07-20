#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "waiting for delta chain..."
while pgrep -f "ignition_delta.py|run_delta.sh" >/dev/null 2>&1; do sleep 60; done
echo "=== [1] direct download gemma-3n-E2B ==="
uv run python download_direct.py unsloth/gemma-3n-E2B models/gemma-3n-E2B || { echo "=== 3N DOWNLOAD FAILED ==="; exit 1; }
echo "=== [2] smoke test jlens on 3n (AltUp) ==="
if uv run python smoke_e.py models/gemma-3n-E2B; then
  echo "=== [3] fit gemma-3n-E2B (50 prompts; PREDICTED dead-zone onset L20 of 30) ==="
  FIT_DIMBATCH=4 uv run python fit_small.py models/gemma-3n-E2B g3n-e2b 50 || { echo "=== 3N FIT FAILED ==="; exit 1; }
  echo "=== [4] geometry g3n-e2b ==="
  uv run python geometry_small.py models/gemma-3n-E2B out/g3n-e2b.jlens.pt out/geometry_g3n-e2b.json
  echo "=== KV-DOSE 3N DONE ==="
else
  echo "=== SMOKE FAILED: falling back to gemma-4-E4B ==="
  uv run python download_direct.py unsloth/gemma-4-E4B models/gemma-4-E4B || { echo "=== E4B DOWNLOAD FAILED ==="; exit 1; }
  echo "=== fit gemma-4-E4B (40 prompts, dim_batch=2; PREDICTED dead-zone onset L24 of 42) ==="
  FIT_DIMBATCH=2 uv run python fit_small.py models/gemma-4-E4B g4-e4b 40 || { echo "=== E4B FIT FAILED ==="; exit 1; }
  uv run python geometry_small.py models/gemma-4-E4B out/g4-e4b.jlens.pt out/geometry_g4-e4b.json
  echo "=== KV-DOSE E4B DONE ==="
fi
