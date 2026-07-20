#!/bin/bash
cd ~/code/jacobian-lens
for i in $(seq 1 200); do
  HF_HUB_ENABLE_HF_TRANSFER=0 uv run python -c "
from huggingface_hub import hf_hub_download
p=hf_hub_download('Qwen/Qwen3.5-4B','model.safetensors-00001-of-00002.safetensors')
print('SHARD1 DONE',p)
" 2>>out/dl_shard.log && { echo 'SHARD1 COMPLETE'; break; }
  echo "retry $i $(date +%H:%M) size=$(du -sh ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B 2>/dev/null|cut -f1)" >> out/dl_shard.log
  sleep 3
done
