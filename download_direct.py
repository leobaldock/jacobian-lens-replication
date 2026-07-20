"""Generic direct-HTTP model downloader (bypasses Xet, which hangs on unsloth
gemma-4 weights and ignores hf_transfer/timeouts). Range-resume + read timeout +
retry; verifies every safetensors file reaches its metadata size.

Usage: python download_direct.py <repo> <outdir>
"""
import sys
import time
from pathlib import Path

import requests
from huggingface_hub import HfApi

REPO, OUTDIR = sys.argv[1], sys.argv[2]
OUT = Path(OUTDIR)
OUT.mkdir(parents=True, exist_ok=True)
BASE = f"https://huggingface.co/{REPO}/resolve/main"
WANT = (".safetensors", ".json", ".model")
SKIP = ("preprocessor_config.json",)
CHUNK = 1 << 20


def sizes():
    info = HfApi().model_info(REPO, files_metadata=True)
    return {s.rfilename: (s.size or 0) for s in info.siblings
            if s.rfilename.endswith(WANT) and s.rfilename not in SKIP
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
    for f in sorted(sz, key=lambda f: sz[f]):
        dl(f, sz[f])
    bad = [f for f, s in sz.items() if f.endswith(".safetensors")
           and (OUT / f).stat().st_size < 0.999 * s]
    if bad:
        print(f"DOWNLOAD INCOMPLETE: {bad}", flush=True)
        raise SystemExit(1)
    print(f"DIRECT DOWNLOAD VERIFIED at {OUT}", flush=True)


if __name__ == "__main__":
    main()
