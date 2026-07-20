#!/bin/bash
set -o pipefail
echo "### NIGHT2 START $(date '+%H:%M')"
echo "### R1 FIT RESUME"
uv run python -u fit_gemma4_e2b.py 50 200 2>&1 | grep -vE "Loading weights|Warning|Hint|pass [0-9]"
echo "### R1 FIT EXIT: $?"
echo "### R1 EVAL"
LENS_PATH=out/gemma4-e2b-it-off200.jlens.pt EVAL_OUT=out/lens_eval_results_off200.json \
  uv run python -u eval_lens.py 2>&1 | grep -vE "Loading weights|Warning|Hint"
echo "### R1 EVAL EXIT: $?"
echo "### SAE TRAINING L12"
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python -u train_sae_l12.py 2>&1 | grep -vE "Warning|Hint" | grep -E "loss|tokens|checkpoint|DONE|Error|Traceback|[0-9]+%" 
echo "### SAE EXIT: $?"
echo "### NIGHT2 ALL DONE"
