"""Robustly download unsloth/gemma-4-E2B (base) using the hf_transfer Rust backend
(fast, chunked, resilient to connection drops) with a short download timeout so a
hung read raises quickly and the retry loop resumes from the .incomplete blob rather
than freezing on a dead socket (which is what kept happening). VERIFY the 10.25GB
model.safetensors is actually full before exiting 0.
"""
import os
import time

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"   # Rust downloader: fast + robust resume
os.environ.pop("HF_HUB_DISABLE_XET", None)
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"    # stalled read -> raise in 30s, not hang

from huggingface_hub import snapshot_download

REPO = "unsloth/gemma-4-E2B"
PATTERNS = ["*.safetensors", "*.json", "*.model", "tokenizer*", "*.txt"]
EXPECT = 10_250_000_000


def big_ok(snap):
    p = os.path.realpath(os.path.join(snap, "model.safetensors"))
    return os.path.exists(p) and os.path.getsize(p) >= 0.98 * EXPECT


n = 0
while True:
    n += 1
    try:
        snap = snapshot_download(REPO, allow_patterns=PATTERNS,
                                 max_workers=4)
        if big_ok(snap):
            print(f"SNAPSHOT VERIFIED (model.safetensors full) at {snap}", flush=True)
            break
        rp = os.path.realpath(os.path.join(snap, "model.safetensors"))
        have = os.path.getsize(rp) / 1e9 if os.path.exists(rp) else 0
        print(f"  attempt {n}: model.safetensors {have:.2f}/10.25 GB; resume in 10s",
              flush=True)
        time.sleep(10)
    except Exception as e:
        print(f"  attempt {n}: {type(e).__name__} {str(e)[:140]}; resume in 10s",
              flush=True)
        time.sleep(10)
