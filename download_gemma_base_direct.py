"""Direct HTTP download of unsloth/gemma-4-E2B into a LOCAL dir, bypassing Xet
entirely (Xet kept hanging at ~610MB and ignores hf_transfer + HF_HUB_DOWNLOAD_TIMEOUT).
The resolve URL serves plain resumable bytes (206 Range) from the CDN. Full control:
Range-resume from the partial, per-read timeout, retry loop, size verification.
Writes to models/gemma-4-E2B-base/. The fit loads from that dir (offline).
"""
import os
import time
from pathlib import Path

import requests
from huggingface_hub import HfApi

REPO = "unsloth/gemma-4-E2B"
OUT = Path("models/gemma-4-E2B-base")
OUT.mkdir(parents=True, exist_ok=True)
BASE = f"https://huggingface.co/{REPO}/resolve/main"
# text-model files only (skip vision/audio preprocessor configs — we strip those towers)
WANT_SUFFIX = (".safetensors", ".json", ".model")
SKIP = ("preprocessor_config.json",)
CHUNK = 1 << 20


def sizes():
    info = HfApi().model_info(REPO, files_metadata=True)
    return {s.rfilename: (s.size or 0) for s in info.siblings
            if s.rfilename.endswith(WANT_SUFFIX) and s.rfilename not in SKIP
            and "/" not in s.rfilename}


def dl(fname, expected):
    path = OUT / fname
    tries = 0
    while True:
        have = path.stat().st_size if path.exists() else 0
        if expected and have >= expected:
            print(f"  {fname}: complete ({have/1e9:.2f}GB)", flush=True)
            return
        tries += 1
        try:
            hdr = {"Range": f"bytes={have}-"} if have else {}
            r = requests.get(f"{BASE}/{fname}", headers=hdr, stream=True,
                             timeout=(10, 30), allow_redirects=True)
            if r.status_code not in (200, 206):
                print(f"  {fname}: HTTP {r.status_code}; retry", flush=True)
                r.close(); time.sleep(5); continue
            with open(path, "ab" if have else "wb") as f:
                for chunk in r.iter_content(CHUNK):
                    if chunk:
                        f.write(chunk)
            r.close()
        except Exception as e:
            now = path.stat().st_size if path.exists() else 0
            print(f"  {fname}: {type(e).__name__} at {now/1e9:.2f}GB (try {tries}); "
                  f"resume in 5s", flush=True)
            time.sleep(5)


def main():
    sz = sizes()
    print(f"files: {list(sz)}", flush=True)
    # big file last so configs are ready fast
    order = sorted(sz, key=lambda f: sz[f])
    for f in order:
        dl(f, sz[f])
    # verify the big one
    msf = OUT / "model.safetensors"
    if msf.exists() and (not sz.get("model.safetensors")
                         or msf.stat().st_size >= 0.999 * sz["model.safetensors"]):
        print(f"DIRECT DOWNLOAD VERIFIED at {OUT}", flush=True)
    else:
        print("DIRECT DOWNLOAD INCOMPLETE", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
