"""Make sherpa-onnx use onnxruntime-gpu's library files instead of its own copies.

sherpa-onnx 1.13.6+cuda was built against the same onnxruntime 1.23.2 build that
ships as onnxruntime-gpu, and its wheel bundles that build again — three times
for libonnxruntime.so alone, since a wheel cannot hold symlinks. Replace each
copy with a symlink to onnxruntime's file: ~280 MB less, and one onnxruntime on
disk as well as in memory. Refuses to link a file that is not byte-identical.
Run once at image build (perception/Dockerfile.driveos).
"""
import hashlib
import os
import sys

import onnxruntime
import sherpa_onnx

ORT = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
LIB = os.path.join(os.path.dirname(sherpa_onnx.__file__), "lib")
# sherpa's file name -> onnxruntime's
LINKS = {
    "libonnxruntime.so": "libonnxruntime.so.1.23.2",
    "libonnxruntime.so.1": "libonnxruntime.so.1.23.2",
    "libonnxruntime.so.1.23.2": "libonnxruntime.so.1.23.2",
    "libonnxruntime_providers_cuda.so": "libonnxruntime_providers_cuda.so",
    "libonnxruntime_providers_shared.so": "libonnxruntime_providers_shared.so",
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


for name, target in LINKS.items():
    ours, theirs = os.path.join(LIB, name), os.path.join(ORT, target)
    if sha256(ours) != sha256(theirs):
        sys.exit(f"[build] {name} in sherpa-onnx differs from onnxruntime-gpu's {target}")
    os.remove(ours)
    os.symlink(theirs, ours)
print(f"[build] sherpa-onnx links {len(LINKS)} onnxruntime files to {ORT}")
