"""Fetch the fixed CUDA Qwen3-ASR runtime and Q5_K_M model on first use.

The cache keeps the release's own layout (`jp511/bin/...`, `jp61/bin/...`,
`model/...`), so every file is fetched under the name it has at the source.
"""
from __future__ import annotations

import os

from utils.install_cuda_bundle import ensure_cuda_bundle

REPO_ID = "wangxinghong/asr-qwen3-0.6b-q5-v1"
REVISION = "c2d880ab7d03c534d3f9a6e0714c286ba3d88a89"
MANIFEST_SHA256 = "d20a18597a6e97b64efdd248d84470596d58c7c4eb31909a2fca9e7539acb51b"
MANIFEST_SIZE = 3944
# Re-hosted on COS like the other model bundles; every file there was
# re-downloaded and re-hashed against the pinned release.json after upload.
COS_URL = ("https://agi-phanthy-dev-1252788780.cos.ap-beijing.myqcloud.com/"
           "public/qwen3-asr/" + REVISION)
BASE_URL = "https://www.modelscope.cn/models/" + REPO_ID + "/resolve/" + REVISION
MODEL_DIR = "/models/qwen3-asr/" + REVISION
MODEL_FILE = "model/qwen3-asr-0.6b-q5_k_m.gguf"
API_URL = (
    "https://modelscope.cn/api/v1/models/" + REPO_ID
    + "/repo?Revision=" + REVISION + "&FilePath={file}"
)


def _sources():
    # COS first, ModelScope as the fallback; the shared downloader probes them and
    # takes the fastest, which is safe because every file is pinned by size and
    # SHA256. An operator's mirror replaces the COS entry.
    return [os.environ.get("QWEN3_ASR_MODEL_BASE_URL") or COS_URL, BASE_URL, API_URL]


# The release ships an Orin (sm_87) runtime only.
RUNTIMES = ("jp511", "jp61")
# The ELF itself, not the release's jp*/bin/qwen3_asr_worker shell launcher: the
# launcher re-exports its own defaults (QWEN3_LID8=1 among them), which would
# make it a second place the worker's environment is decided.
WORKER = "qwen3_asr_worker.native"


def ensure_release(model_dir, family=None, on_status=None):
    """Install the runtime for this host's family; serialize shared-cache first use.

    The family comes from select_bundle_family() — the importable TensorRT and
    the kernel — like every other per-JetPack bundle; `family` overrides it.
    """
    from utils.model_downloader import select_bundle_family

    try:
        prefix = select_bundle_family(dict.fromkeys(RUNTIMES), family)
    except RuntimeError as exc:
        raise RuntimeError(
            "Qwen3-ASR Q5 runs only on Jetson Orin with JetPack 5.1.1 or 6.1; "
            f"choose another ASR model ({exc})") from exc
    # qwen3_asr_worker.native links libtranscribe/libggml statically (no
    # jp*/lib/*.so.* files in the release), while dpkg-deb -x preserves the
    # internal SONAME symlinks inside cuda-runtime/.
    return ensure_cuda_bundle(
        "qwen3-asr",
        "Qwen3-ASR",
        model_dir,
        prefix,
        _sources(),
        MANIFEST_SIZE,
        MANIFEST_SHA256,
        WORKER,
        [MODEL_FILE, "LICENSE.qwen3-asr", "LICENSE.transcribe.cpp", "MODEL_CARD.json"],
        on_status=on_status,
    )
