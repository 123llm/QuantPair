"""Fetch InternVL3-2B-hf (the transformers-native release) through hf-mirror.

The non-Qwen model of the third review round. Run in WSL from the project root:
  HF_ENDPOINT=https://hf-mirror.com .venv/bin/python code/scripts/rev3_fetch_internvl.py
Retries until every file is present; snapshot_download skips completed files.
"""
import time

from huggingface_hub import snapshot_download

REPO = "OpenGVLab/InternVL3-2B-hf"
DST = "models/OpenGVLab__InternVL3-2B-hf"

for attempt in range(20):
    try:
        p = snapshot_download(REPO, local_dir=DST, max_workers=4)
        print("done", p, flush=True)
        break
    except Exception as e:  # network errors on the mirror are routine
        print(f"attempt {attempt}: {type(e).__name__}: {e}", flush=True)
        time.sleep(15)
