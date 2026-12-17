"""Fetch the fixed CUDA Qwen3-ASR runtime and Q5_K_M model on first use.

The cache keeps the release's own layout (`jp511/bin/...`, `jp61/bin/...`,
`model/...`), so every file is fetched under the name it has at the source.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess

REPO_ID = "wangxinghong/asr-qwen3-0.6b-q5-v1"
REVISION = "c2d880ab7d03c534d3f9a6e0714c286ba3d88a89"
MANIFEST_SHA256 = "d20a18597a6e97b64efdd248d84470596d58c7c4eb31909a2fca9e7539acb51b"
MANIFEST_SIZE = 3944
BASE_URL = "https://www.modelscope.cn/models/" + REPO_ID + "/resolve/" + REVISION
MODEL_DIR = "/models/qwen3-asr/" + REVISION
MODEL_FILE = "model/qwen3-asr-0.6b-q5_k_m.gguf"
API_URL = (
    "https://modelscope.cn/api/v1/models/" + REPO_ID
    + "/repo?Revision=" + REVISION + "&FilePath={file}"
)


def _sources():
    # Match other bundles: an operator's verified mirror replaces the first
    # source, while the fixed public endpoint remains available for fallback.
    return [os.environ.get("QWEN3_ASR_MODEL_BASE_URL") or BASE_URL, API_URL]


def ensure_release(model_dir, jetpack, on_status=None):
    """Install one JetPack runtime; serialize shared-cache first use."""
    if jetpack not in ("511", "61"):
        raise RuntimeError(
            "Qwen3-ASR Q5 requires JetPack 5.1.1 or 6.1; "
            "QWEN3_ASR_JP_VERSION must be 511 or 61"
        )
    prefix = "jp" + jetpack
    from utils.model_downloader import ensure_verified_bundle
    from utils.model_progress import fetch_status

    sources = _sources()
    progress, _ = fetch_status(on_status, "Qwen3-ASR")
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    runtime = root / prefix
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ensure_verified_bundle(
            "qwen3-asr-manifest", str(root), sources,
            {"release.json": {"size": MANIFEST_SIZE, "sha256": MANIFEST_SHA256}},
        )
        manifest = json.loads((root / "release.json").read_text())
        files = {item["path"]: item for item in manifest["files"]}
        worker = prefix + "/bin/qwen3_asr_worker"
        if worker not in files:
            raise RuntimeError("Qwen3-ASR release has no worker for JetPack " + jetpack)
        wanted = [name for name in files if name.startswith(prefix + "/")]
        wanted += [MODEL_FILE, "LICENSE.qwen3-asr", "LICENSE.transcribe.cpp", "MODEL_CARD.json"]
        ensure_verified_bundle(
            "qwen3-asr", str(root), sources,
            {name: {"size": files[name]["size"], "sha256": files[name]["sha256"]}
             for name in wanted},
            progress_cb=progress,
        )
        for program in (runtime / "bin").iterdir():
            program.chmod(0o755)
        # qwen3_asr_worker.native links libtranscribe/libggml statically (no
        # jp*/lib/*.so.* files in the release), while dpkg-deb -x preserves the
        # internal SONAME symlinks inside cuda-runtime/.
        # Private CUDA 11.8 runtime (JP5 compat+cudart+cublas; JP6 cudart+cublas
        # paired with host CUDA 12.6 driver). Never installed into system paths.
        packages = manifest.get("cuda_runtime_packages", {}).get(prefix, [])
        cuda_root = runtime / "cuda-runtime"
        marker = cuda_root / ".release"
        if packages and (not marker.is_file() or marker.read_text() != MANIFEST_SHA256):
            for package in packages:
                archive = runtime / package["filename"]
                progress, stage = fetch_status(on_status, "Qwen3-ASR CUDA runtime")
                ensure_verified_bundle(
                    "qwen3-asr-cuda", str(runtime), package["url"].rsplit("/", 1)[0],
                    {package["filename"]: {"size": package["size"],
                                           "sha256": package["sha256"]}},
                    progress_cb=progress,
                )
                if stage:
                    stage("extract")
                subprocess.run(["dpkg-deb", "-x", str(archive), str(cuda_root)], check=True)
                archive.unlink()
            marker.write_text(MANIFEST_SHA256)
    return runtime / "bin" / "qwen3_asr_worker"
