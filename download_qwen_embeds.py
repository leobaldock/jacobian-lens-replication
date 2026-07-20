"""Download the unembedding matrices for the remaining Qwen lens sizes so the B2
scale curve can report cos(jlens, unembed) at every size, not just 4B.

Tied models (0.8B, 1.7B): unembed = embed_tokens.weight. Untied (8B): need
lm_head.weight, which lives in a specific shard per the index. Downloads resume
.incomplete blobs, retry forever (HF unauthenticated throttling drops large files
mid-transfer). Extracts just the tensor to out/embeds/<name>_unembed.pt (fp16).
"""
import json
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

TARGETS = [
    # (short name, repo, prefer_lm_head) — actual key resolved from the index,
    # since some repos nest the LM (model.language_model.embed_tokens.weight)
    ("qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B", False),
    ("qwen3-1.7B", "Qwen/Qwen3-1.7B", False),
    ("qwen3-8B", "Qwen/Qwen3-8B", True),
]
OUT = Path("out/embeds")
OUT.mkdir(parents=True, exist_ok=True)


def download_retry(repo, fname):
    while True:
        try:
            return hf_hub_download(repo, fname)
        except Exception as e:
            print(f"  {repo}/{fname}: {type(e).__name__} {str(e)[:120]}; retry in 20s",
                  flush=True)
            time.sleep(20)


def resolve_key(repo, prefer_lm_head):
    """Resolve the unembed tensor key + shard from the index (handles nested
    language_model prefixes). Returns (key, shard_filename)."""
    idx = json.load(open(download_retry(repo, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    if prefer_lm_head:
        cands = [k for k in wm if k.endswith("lm_head.weight")]
    else:
        cands = [k for k in wm if k.endswith("embed_tokens.weight")
                 and "visual" not in k and "audio" not in k]
    if not cands:
        raise KeyError(f"{repo}: no unembed candidate in index")
    key = sorted(cands, key=len)[0]
    return key, wm[key]


def main():
    for name, repo, prefer_lm_head in TARGETS:
        dest = OUT / f"{name}_unembed.pt"
        if dest.exists():
            print(f"{name}: already extracted, skip", flush=True)
            continue
        key, fname = resolve_key(repo, prefer_lm_head)
        print(f"{name}: downloading {fname} from {repo}...", flush=True)
        path = download_retry(repo, fname)
        with safe_open(path, framework="pt") as f:
            if key not in f.keys():
                print(f"{name}: FAILED — {key} not in {fname}; keys sample: "
                      f"{list(f.keys())[:5]}", flush=True)
                continue
            t = f.get_tensor(key).to(torch.float16)
        torch.save(t, dest)
        print(f"{name}: EXTRACTED {key} {tuple(t.shape)} -> {dest}", flush=True)
    print("ALL EMBEDS DONE", flush=True)


if __name__ == "__main__":
    main()
