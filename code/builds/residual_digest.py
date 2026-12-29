"""A per-tensor digest of a safetensors file, so two copies can be compared
without moving 16 GB. The file's byte length can differ between machines purely
because the JSON header is laid out differently; what has to match is the tensor
data and the shapes and dtypes it is read back with."""
import hashlib
import sys
from safetensors import safe_open

path = sys.argv[1]
h = hashlib.sha256()
keys = []
with safe_open(path, framework="pt") as f:
    for k in sorted(f.keys()):
        t = f.get_tensor(k)
        keys.append(k)
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.contiguous().view(-1).numpy().tobytes())
        del t
print("tensors", len(keys))
print("digest", h.hexdigest())
