"""Make sherpa-onnx use onnxruntime-gpu's library files instead of its own copies.

sherpa-onnx+cuda is built against the same onnxruntime-gpu build installed in
the image, and its wheel bundles that build again — multiple copies of
libonnxruntime.so, since a wheel cannot hold symlinks. Replace each copy with a
symlink to onnxruntime's file: ~280 MB less on disk, and one onnxruntime shared
library in memory. Refuses to link any file that is not byte-identical.

Run once at image build (perception/Dockerfile.driveos and Dockerfile.jp71).
"""

import glob
import hashlib
import os
import sys

import onnxruntime
import sherpa_onnx

ORT = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
LIB = os.path.join(os.path.dirname(sherpa_onnx.__file__), "lib")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


versioned = sorted(
    os.path.basename(p)
    for p in glob.glob(os.path.join(ORT, "libonnxruntime.so.*"))
    if os.path.isfile(p) and not os.path.islink(p)
)
if len(versioned) != 1:
    sys.exit(f"[build] expected exactly one versioned libonnxruntime.so.* in {ORT}, got {versioned}")
ort_main = versioned[0]

links = {
    "libonnxruntime_providers_cuda.so": "libonnxruntime_providers_cuda.so",
    "libonnxruntime_providers_shared.so": "libonnxruntime_providers_shared.so",
}
for path in sorted(glob.glob(os.path.join(LIB, "libonnxruntime.so*"))):
    name = os.path.basename(path)
    if name in ("libonnxruntime.so", "libonnxruntime.so.1", ort_main):
        links[name] = ort_main

linked = 0
for name, target in links.items():
    ours, theirs = os.path.join(LIB, name), os.path.join(ORT, target)
    if not os.path.exists(ours):
        sys.exit(f"[build] expected {name} in sherpa-onnx ({LIB})")
    if not os.path.exists(theirs):
        sys.exit(f"[build] expected {target} in onnxruntime ({ORT})")
    if sha256(ours) != sha256(theirs):
        sys.exit(f"[build] {name} in sherpa-onnx differs from onnxruntime-gpu's {target}")
    os.remove(ours)
    os.symlink(theirs, ours)
    linked += 1

print(f"[build] sherpa-onnx links {linked} onnxruntime files ({ort_main}) to {ORT}")
