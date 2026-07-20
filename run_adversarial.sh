#!/bin/bash
set -o pipefail
echo "### F1: logit-lens baseline"
uv run python -u eval_lens.py --logit-lens 2>&1 | grep -vE "Loading weights|Warning|Hint"
echo "### F1 EXIT: $?"
echo "### F3: error dissociation"
uv run python -u error_dissociation.py 2>&1 | grep -vE "Loading weights|Warning|Hint"
echo "### F3 EXIT: $?"
echo "### F2: alternative steering directions"
uv run python -u probe_swap_altdirs.py 2>&1 | grep -vE "Loading weights|Warning|Hint"
echo "### F2 EXIT: $?"
echo "### ALL DONE"
