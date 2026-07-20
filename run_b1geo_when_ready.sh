#!/bin/bash
cd ~/code/jacobian-lens
echo "### waiting for shard 1 symlink (=complete)..."
for i in $(seq 1 600); do
  if ls ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/model.safetensors-00001-of-00002.safetensors >/dev/null 2>&1; then
    echo "### shard 1 complete $(date +%H:%M)"; break
  fi
  sleep 20
done
uv run python -u b1_qwen_geometry.py 2>&1 | grep -vE "Warning|Hint"
echo "### B1GEO EXIT $?"
