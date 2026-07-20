#!/bin/bash
set -o pipefail
cd ~/code/jacobian-lens
echo "### PIPELINE ARMED, waiting for SAE pid 46815 (23:29)"
while kill -0 46815 2>/dev/null; do sleep 60; done
echo "### SAE FINISHED (23:29). Starting GPU experiments."
sleep 10
run () { echo "### $1"; PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python -u "$2" 2>&1 | grep -vE "Loading weights|Warning|Hint"; echo "### $1 EXIT: ${PIPESTATUS[0]}"; }
run "BAND_DECOMPOSE (read/hold/broadcast causal test)" band_decompose.py
run "SELECTIVITY_READABILITY (F4: on-demand workspace)" selectivity_readability.py
if ls out/sae-l12/**/*.safetensors >/dev/null 2>&1; then
  run "SAE_ANALYSIS (third readout basis at L12)" sae_analysis.py
else
  echo "### NO SAE CHECKPOINT, skipping SAE analysis"
fi
echo "### PIPELINE DONE (23:29)"
