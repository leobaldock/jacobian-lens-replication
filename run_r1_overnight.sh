#!/bin/bash
set -o pipefail
echo "### R1 FIT: 50 prompts, offset 200"
uv run python -u fit_gemma4_e2b.py 50 200 2>&1 | grep -vE "Loading weights|Warning|Hint|pass [0-9]"
echo "### R1 FIT EXIT: $?"
echo "### R1 EVAL: suites against refit lens"
LENS_PATH=out/gemma4-e2b-it-off200.jlens.pt EVAL_OUT=out/lens_eval_results_off200.json \
  uv run python -u eval_lens.py 2>&1 | grep -vE "Loading weights|Warning|Hint"
echo "### R1 EVAL EXIT: $?"
echo "### R1 ALL DONE"
