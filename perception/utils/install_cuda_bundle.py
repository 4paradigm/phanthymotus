"""Shared verified installer for native CUDA ASR worker bundles.

Both Whisper Turbo and Qwen3-ASR ship a pinned `release.json` manifest,
platform-prefixed worker binaries, model weights, and optional private CUDA
`.deb` packages unpacked locally under `<runtime>/cuda-runtime`.
"""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import subprocess

# NVIDIA's ubuntu2004/arm64 CUDA packages that the releases list, mirrored on
# COS under their original file names. Tried before NVIDIA's own host; the
# package's pinned size and SHA256 make either source safe.
CUDA_DEB_MIRROR = ("https://agi-phanthy-dev-1252788780.cos.ap-beijing.myqcloud.com/"
                   "public/cuda-debs/ubuntu2004-arm64")


def ensure_cuda_bundle(
    bundle_key,
    display_name,
    model_dir,
    prefix,
    sources,
    manifest_size,
    manifest_sha256,
    worker_name,
    extra_files,
    *,
    extra_prefixes=(),
    overrides=None,
    overrides_url="",
    extra_bundles=(),
    require_manifest_worker=True,
    post_install=None,
    on_status=None,
):
    """Install one platform runtime; serialize shared-cache first use."""
    from utils.model_downloader import ensure_verified_bundle
    from utils.model_progress import fetch_status

    progress, _ = fetch_status(on_status, display_name)
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    runtime = root / prefix
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ensure_verified_bundle(
            bundle_key + "-manifest",
            str(root),
            sources,
            {"release.json": {"size": manifest_size, "sha256": manifest_sha256}},
        )
        manifest = json.loads((root / "release.json").read_text())
        files = {item["path"]: item for item in manifest["files"]}
        worker_rel = prefix + "/bin/" + worker_name
        if require_manifest_worker and worker_rel not in files:
            raise RuntimeError(f"{display_name} release has no worker for {prefix}")
        prefixes = (prefix + "/",) + tuple(extra_prefixes)
        wanted = [name for name in files if name.startswith(prefixes)] + list(extra_files)
        override_map = overrides or {}
        ensure_verified_bundle(
            bundle_key,
            str(root),
            sources,
            {name: {"size": files[name]["size"], "sha256": files[name]["sha256"]}
             for name in wanted if name not in override_map},
            progress_cb=progress,
        )
        if override_map:
            ensure_verified_bundle(
                bundle_key + "-overrides",
                str(root),
                overrides_url,
                override_map,
                progress_cb=progress,
            )
        for extra_key, extra_url, extra_spec in extra_bundles:
            ensure_verified_bundle(
                extra_key, str(root), extra_url, extra_spec, progress_cb=progress,
            )
        for program in (runtime / "bin").iterdir():
            program.chmod(0o755)
        if post_install is not None:
            post_install(root, runtime)
        packages = manifest.get("cuda_runtime_packages", {}).get(prefix, [])
        cuda_root = runtime / "cuda-runtime"
        marker = cuda_root / ".release"
        if packages and (not marker.is_file() or marker.read_text() != manifest_sha256):
            for package in packages:
                archive = runtime / package["filename"]
                cuda_progress, stage = fetch_status(on_status, display_name + " CUDA runtime")
                ensure_verified_bundle(
                    bundle_key + "-cuda",
                    str(runtime),
                    [CUDA_DEB_MIRROR, package["url"].rsplit("/", 1)[0]],
                    {package["filename"]: {"size": package["size"],
                                           "sha256": package["sha256"]}},
                    progress_cb=cuda_progress,
                )
                if stage:
                    stage("extract")
                subprocess.run(["dpkg-deb", "-x", str(archive), str(cuda_root)], check=True)
                archive.unlink()
            marker.write_text(manifest_sha256)
    return runtime / "bin" / worker_name
