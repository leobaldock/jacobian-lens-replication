#!/bin/bash
cd ~/code/jacobian-lens
for i in $(seq 1 300); do
  HF_HUB_ENABLE_HF_TRANSFER=0 uv run python -c "
from huggingface_hub import hf_hub_download
for f in ['model.safetensors-00002-of-00002.safetensors','config.json','tokenizer.json','tokenizer_config.json','generation_config.json','model.safetensors.index.json','vocab.json','merges.txt']:
    try: hf_hub_download('Qwen/Qwen3.5-4B',f)
    except Exception as e: print('skip',f,repr(e)[:60])
print('SHARD2+CFG DONE')
" 2>>out/dl_shard2.log && { echo 'SHARD2 COMPLETE'; break; }
  sleep 3
done
