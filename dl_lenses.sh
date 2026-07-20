#!/bin/bash
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"
mkdir -p out

for key in q08 q17 q8; do
  case "$key" in
    q08) filename="qwen3.5-0.8b/jlens/Salesforce-wikitext/Qwen3.5-0.8B_jacobian_lens.pt" ;;
    q17) filename="qwen3-1.7b/jlens/Salesforce-wikitext/Qwen3-1.7B_jacobian_lens.pt" ;;
    q8) filename="qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt" ;;
    *) echo "unknown lens key: $key" >&2; exit 2 ;;
  esac
  for _attempt in $(seq 1 100); do
    HF_HUB_ENABLE_HF_TRANSFER=0 uv run python -c "
from huggingface_hub import hf_hub_download
p=hf_hub_download('neuronpedia/jacobian-lens',revision='qwen-n1000',filename='$filename')
print('DONE $key',p)" 2>>out/dl_lenses.log && { echo "$key COMPLETE"; break; }
    sleep 3
  done
done
echo "ALL LENSES DONE"
