#!/bin/bash
cd ~/code/jacobian-lens
run(){ echo "### $1 $(date +%H:%M)"; PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 uv run python -u "$2" 2>&1 | grep -vE "Loading|Warning|Hint"; echo "### $1 EXIT ${PIPESTATUS[0]}"; }
run "C2 sentiment cartography" c2_sentiment.py
run "C5 EQ directed modulation" c5_eq.py
run "C1 SAE detection" c1_sae_detect.py
echo "### C-TRACK DONE $(date +%H:%M)"
