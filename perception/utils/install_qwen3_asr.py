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


def ensure_release(model_dir, jetpack, on_status=None):
    """Install one JetPack runtime; serialize shared-cache first use."""
    if jetpack not in ("511", "61"):
        # Only an sm_87 (Jetson Orin) runtime is published. Thor (JetPack 7) and
        # DRIVE OS images reach here with another value or none at all.
        platform = "JetPack " + jetpack if jetpack else "a non-JetPack image"
        raise RuntimeError(
            "Qwen3-ASR Q5 runs only on Jetson Orin with JetPack 5.1.1 or 6.1, "
            f"not on {platform}; choose another ASR model"
        )
    # qwen3_asr_worker.native links libtranscribe/libggml statically (no
    # jp*/lib/*.so.* files in the release), while dpkg-deb -x preserves the
    # internal SONAME symlinks inside cuda-runtime/.
    return ensure_cuda_bundle(
        "qwen3-asr",
        "Qwen3-ASR",
        model_dir,
        "jp" + jetpack,
        _sources(),
        MANIFEST_SIZE,
        MANIFEST_SHA256,
        "qwen3_asr_worker",
        [MODEL_FILE, "LICENSE.qwen3-asr", "LICENSE.transcribe.cpp", "MODEL_CARD.json"],
        on_status=on_status,
    )
