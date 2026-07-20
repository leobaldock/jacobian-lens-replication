#!/bin/bash
cd ~/code/jacobian-lens
echo "### waiting for Qwen model download..."
for i in $(seq 1 120); do
  if grep -q "MODEL DONE\|DOWNLOAD DONE" out/qwen_download2.log 2>/dev/null; then break; fi
  sleep 15
done
echo "### model ready, launching B1 $(date +%H:%M)"
PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 uv run python -u b1_qwen.py 2>&1 | grep -vE "Loading|Warning|Hint"
echo "### B1 EXIT $?"
