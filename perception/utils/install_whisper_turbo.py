"""Fetch the fixed CUDA Whisper runtime and Q5 model on first use.

The cache keeps the release's own layout (`jp61/bin/…`, `model/…`), so every
file is fetched under the name it has at the source.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess

REVISION = "de38ee8d9f5ae6399194a19a92028448ed26ab78"
MANIFEST_SHA256 = "330f6882f40a92d091eccccf53b7c1a0f535f8708b9f47343aed68069864f46f"
MANIFEST_SIZE = 8095
BASE_URL = ("https://www.modelscope.cn/models/"
            "Flame4pd/asr-whisper-large-v3-turbo-q5-v1/resolve/" + REVISION)
MODEL_DIR = "/models/whisper-turbo/" + REVISION
MODEL_FILE = "model/ggml-large-v3-turbo-q5_0.bin"
API_URL = ("https://modelscope.cn/api/v1/models/"
           "Flame4pd/asr-whisper-large-v3-turbo-q5-v1/repo?Revision="
           + REVISION + "&FilePath={file}")

# This revision's JetPack 5 libwhisper and worker link against glibc 2.34, and
# the JP5 image has 2.31: the worker exits before printing anything. These two
# are the same sources (the release's source/whisper.cpp and
# source/whisper_turbo_worker.cc, headers from whisper.cpp 2eeeba5) rebuilt in
# the jp5.11 perception image, with the GGML_USE_CUDA/GGML_USE_CPU that ggml's
# CMake hands its dependents. They reproduce the previous working JP5 runtime
# on every clip measured. Drop this once the release ships its own fix.
OVERRIDES_URL = ("https://agi-phanthy-dev-1252788780.cos.ap-beijing.myqcloud.com/"
                 "public/whisper-turbo/de38ee8-jp511-glibc231")
OVERRIDES = {
    "511": {
        "jp511/lib/libwhisper.so.1.8.3": {
            "size": 555016,
            "sha256": "48c993a507b1d678814957722fae5130f732c2c92b6d7a3c57a036eeb3da2c21"},
        "jp511/bin/whisper_turbo_worker.native": {
            "size": 204376,
            "sha256": "99a8343cd8c763340a112fb807306a64f85d6bcf3dded836604c719d369832df"},
    },
}


def _sources():
    # Match other bundles: an operator's verified mirror replaces the first
    # source, while the fixed public endpoint remains available for fallback.
    return [os.environ.get("WHISPER_TURBO_MODEL_BASE_URL") or BASE_URL, API_URL]


def ensure_release(model_dir, jetpack, on_status=None):
    """Install one JetPack runtime; serialize shared-cache first use."""
    if jetpack not in ("511", "61"):
        raise RuntimeError("Whisper Turbo requires JetPack 5.1.1 or 6.1; "
                           "WHISPER_TURBO_JP_VERSION must be 511 or 61")
    from utils.model_downloader import ensure_verified_bundle
    from utils.model_progress import fetch_status

    sources = _sources()
    progress, _ = fetch_status(on_status, "Whisper Turbo")
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    runtime = root / ("jp" + jetpack)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ensure_verified_bundle("whisper-turbo-manifest", str(root), sources,
                               {"release.json": {"size": MANIFEST_SIZE,
                                                 "sha256": MANIFEST_SHA256}})
        manifest = json.loads((root / "release.json").read_text())
        files = {item["path"]: item for item in manifest["files"]}
        worker = "jp" + jetpack + "/bin/whisper_turbo_worker"
        if worker not in files:
            raise RuntimeError("Whisper release has no worker for JetPack " + jetpack)
        wanted = [name for name in files
                  if name.startswith(("jp" + jetpack + "/", "lora/"))]
        wanted += [MODEL_FILE,
                   "LICENSE.whisper", "LICENSE.whisper.cpp", "MODEL_CARD.json"]
        overrides = OVERRIDES.get(jetpack, {})
        ensure_verified_bundle(
            "whisper-turbo", str(root), sources,
            {name: {"size": files[name]["size"], "sha256": files[name]["sha256"]}
             for name in wanted if name not in overrides},
            progress_cb=progress)
        if overrides:
            ensure_verified_bundle("whisper-turbo-overrides", str(root), OVERRIDES_URL,
                                   overrides, progress_cb=progress)
        for program in (runtime / "bin").iterdir():
            program.chmod(0o755)
        # Worker looks for <dirname(model)>/lora/*.wslr; bridge sibling lora/.
        lora_link = (root / MODEL_FILE).parent / "lora"
        if (root / "lora").is_dir() and not (lora_link.is_symlink() and os.readlink(lora_link) == "../lora"):
            lora_link.unlink(missing_ok=True)
            lora_link.symlink_to("../lora")
        # Releases carry canonical libraries; recreate loader aliases locally.
        for real in sorted((runtime / "lib").glob("*.so.*.*")):
            library, version = real.name.split(".so.", 1)
            for alias in (library + ".so", library + ".so." + version.split(".")[0]):
                link = real.with_name(alias)
                if link.is_symlink() and os.readlink(link) == real.name:
                    continue
                link.unlink(missing_ok=True)
                link.symlink_to(real.name)
        # JP5 needs a private CUDA 11.8 runtime for lazy module loading. Never
        # install these packages into the system used by other plugins.
        packages = manifest.get("cuda_runtime_packages", {}).get("jp" + jetpack, [])
        cuda_root = runtime / "cuda-runtime"
        marker = cuda_root / ".release"
        if packages and (not marker.is_file() or marker.read_text() != MANIFEST_SHA256):
            for package in packages:
                archive = runtime / package["filename"]
                progress, stage = fetch_status(on_status, "Whisper Turbo CUDA runtime")
                ensure_verified_bundle(
                    "whisper-turbo-cuda", str(runtime), package["url"].rsplit("/", 1)[0],
                    {package["filename"]: {"size": package["size"],
                                            "sha256": package["sha256"]}}, progress_cb=progress)
                if stage:
                    stage("extract")
                subprocess.run(["dpkg-deb", "-x", str(archive), str(cuda_root)], check=True)
                archive.unlink()
            marker.write_text(MANIFEST_SHA256)
    return runtime / "bin" / "whisper_turbo_worker"
