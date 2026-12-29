"""One manifest, several machines.

The manifests record absolute image paths from the machine that built them. A
second, rewritten copy per machine would be one more thing that can drift out of
step with the first, so instead one pair of environment variables moves the
prefix at read time and the manifest files themselves stay byte-identical
everywhere -- which also means the hashes in the data report keep meaning
something.

  QUANTPAIR_IMAGE_FROM  the prefix recorded in the manifest (default: the
                        workstation's project root)
  QUANTPAIR_IMAGE_TO    where that prefix lives on this machine; empty means the
                        paths are already right, which is the workstation's case
"""
from __future__ import annotations

import os

_FROM = os.environ.get("QUANTPAIR_IMAGE_FROM", "/opt/quantpair/")
_TO = os.environ.get("QUANTPAIR_IMAGE_TO", "")


def image_path(p: str) -> str:
    if _TO and isinstance(p, str) and p.startswith(_FROM):
        return _TO.rstrip("/") + "/" + p[len(_FROM):]
    return p
