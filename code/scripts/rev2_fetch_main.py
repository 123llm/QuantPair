"""Fetch the formal split's clean images on a machine that has only the manifest.

The link from the workstation to the lab A100 carries about 0.01 MB/s, so the
images are taken from the same mirror the workstation used and accepted only if
their sha256 equals the one recorded in the manifest. A file is written under a
temporary name and renamed after the hash matches, so a partial download can
never stand in for an image.
"""
import hashlib
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = "/srv/quantpair"
URL = "https://hf-mirror.com/datasets/yifeiz29/NIPS2017-AdvSuite/resolve/main/clean/"
items = [json.loads(l) for l in open(f"{ROOT}/data/nips17/manifest_main.jsonl") if l.strip()]


def path_of(it):
    return it["image"].replace("/opt/quantpair/", ROOT + "/")


def ok(it):
    p = path_of(it)
    return os.path.exists(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == it["image_sha256"]


def fetch(it):
    if ok(it):
        return True
    p = path_of(it)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    for _ in range(6):
        try:
            data = urllib.request.urlopen(URL + os.path.basename(p), timeout=120).read()
            if hashlib.sha256(data).hexdigest() == it["image_sha256"]:
                tmp = p + ".rev2part"
                open(tmp, "wb").write(data)
                os.replace(tmp, p)
                return True
        except Exception:
            pass
    return False


with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as ex:
    res = list(ex.map(fetch, items))
print(f"formal split: {sum(res)}/{len(items)} images present with the recorded sha256")
