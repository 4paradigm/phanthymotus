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

# libwhisper and the worker are replaced on both lines, rebuilt from the
# release's own sources plus tools/whisper_turbo/*.patch by
# tools/whisper_turbo/build.sh (which reproduces these bytes):
#
# - Language stickiness. ja/ru adapters change the encoder, so auto mode used to
#   encode twice for them: base for LID, then with the adapter. The worker now
#   encodes with the previous utterance's adapter first and transcribes from
#   that encoding when LID on it still says the same language (p >= 0.9). Same
#   transcripts on all 69 clips measured; ja/ru auto 1308 -> 727 ms (Orin 6) and
#   1802 -> 994 ms (Orin 5) when the language does not change. th is excluded:
#   its adapter pulls zh/en audio to th.
# - JetPack 5: the release's jp511 binaries need GLIBC_2.34 and the jp5.11 image
#   has 2.31, so the worker could not start. These are built inside the image.
#
# Drop this once a release ships both.
OVERRIDES_URL = ("https://agi-phanthy-dev-1252788780.cos.ap-beijing.myqcloud.com/"
                 "public/whisper-turbo/de38ee8-sticky-20261210")
OVERRIDES = {
    "61": {
        "jp61/lib/libwhisper.so.1.8.3": {
            "size": 560264,
            "sha256": "7aee2c1dec5998c3569cf6a3165868b5f5d21e978eb065eb060f605f5a4227ed"},
        "jp61/bin/whisper_turbo_worker": {
            "size": 224912,
            "sha256": "e066206afe9eab8df0b0978d6a57087ef0f746dea6eb6a12134ce055f78dc504"},
    },
    "511": {
        "jp511/lib/libwhisper.so.1.8.3": {
            "size": 563256,
            "sha256": "8591cd888b77c7b8a611282144fa464ee18a6a369137eb580f9148903b2ca52e"},
        "jp511/bin/whisper_turbo_worker.native": {
            "size": 205400,
            "sha256": "2f9bb7660d3b0f53c065cee18c0c9f05afc94981d0df19e9f0b50a2fb6c6a26c"},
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
