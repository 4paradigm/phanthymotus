"""Make sherpa-onnx use onnxruntime-gpu's library files instead of its own copies.

sherpa-onnx+cuda is built against the same onnxruntime-gpu build installed in
this image, and its wheel bundles that build again — multiple copies of
libonnxruntime.so, since a wheel cannot hold symlinks. Replace each copy with a
symlink to onnxruntime's file: ~280 MB less on disk, and one onnxruntime shared
library in memory. Refuses to leave any unlinked libonnxruntime.so* behind or
link any file that is not byte-identical.

Run once at image build (perception/Dockerfile.driveos and Dockerfile.jp71).
"""

import glob
import hashlib
import os
import sys


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def link_shared_onnxruntime(ort_capi_dir: str, sherpa_lib_dir: str) -> tuple[int, str]:
    versioned = sorted(
        os.path.basename(p)
        for p in glob.glob(os.path.join(ort_capi_dir, "libonnxruntime.so.*"))
        if os.path.isfile(p) and not os.path.islink(p)
    )
    if len(versioned) != 1:
        sys.exit(
            f"[build] expected exactly one versioned libonnxruntime.so.* in {ort_capi_dir}, got {versioned}"
        )
    ort_main = versioned[0]

    allowed_ort_names = {"libonnxruntime.so", "libonnxruntime.so.1", ort_main}
    found_ort = sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(sherpa_lib_dir, "libonnxruntime.so*"))
    )
    unexpected = [name for name in found_ort if name not in allowed_ort_names]
    if unexpected:
        sys.exit(
            f"[build] sherpa-onnx ({sherpa_lib_dir}) bundles unexpected libonnxruntime files "
            f"{unexpected} (onnxruntime-gpu has {ort_main}); refusing to leave duplicate ORT copies"
        )
    if ort_main not in found_ort:
        sys.exit(
            f"[build] expected {ort_main} in sherpa-onnx ({sherpa_lib_dir}); found {found_ort}"
        )

    links = {
        "libonnxruntime_providers_cuda.so": "libonnxruntime_providers_cuda.so",
        "libonnxruntime_providers_shared.so": "libonnxruntime_providers_shared.so",
    }
    for name in found_ort:
        links[name] = ort_main

    linked = 0
    for name, target in links.items():
        ours, theirs = os.path.join(sherpa_lib_dir, name), os.path.join(ort_capi_dir, target)
        if not os.path.exists(ours):
            sys.exit(f"[build] expected {name} in sherpa-onnx ({sherpa_lib_dir})")
        if not os.path.exists(theirs):
            sys.exit(f"[build] expected {target} in onnxruntime ({ort_capi_dir})")
        if sha256(ours) != sha256(theirs):
            sys.exit(f"[build] {name} in sherpa-onnx differs from onnxruntime-gpu's {target}")
        os.remove(ours)
        os.symlink(theirs, ours)
        linked += 1

    return linked, ort_main


def main() -> None:
    import onnxruntime
    import sherpa_onnx

    ort_capi_dir = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
    sherpa_lib_dir = os.path.join(os.path.dirname(sherpa_onnx.__file__), "lib")
    linked, ort_main = link_shared_onnxruntime(ort_capi_dir, sherpa_lib_dir)
    print(f"[build] sherpa-onnx links {linked} onnxruntime files ({ort_main}) to {ort_capi_dir}")


if __name__ == "__main__":
    main()
