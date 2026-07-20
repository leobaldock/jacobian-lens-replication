#!/bin/bash
while [ "$(date +%H%M)" \< "2200" ]; do sleep 60; done
cd ~/code/jacobian-lens
PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8 caffeinate -is ./run_night2.sh > out/night2.log 2>&1
