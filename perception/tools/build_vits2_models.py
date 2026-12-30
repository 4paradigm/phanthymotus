"""Build or verify a shared VITS2 v6 TensorRT 10.x release (jp71 / dos70)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory


SUPPORTED_FAMILIES = ("jp71", "dos70")
CHECKSUMS = "vits2.sha256"
FRONTEND_FILES = ("config.json", "frontend_data", "nltk_data", "tn_cache")
MODEL_NAMES = ("encoder_duration", "flow", "decoder")


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(source, "sha256").hexdigest()
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def release_files(root: Path) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unexpected file type in VITS2 bundle: {path}")
        if path.is_file() and path != root / CHECKSUMS:
            files.append(path)
    return files


def _detect_family(root: Path) -> str:
    engines_root = root / "engines"
    if not engines_root.is_dir():
        raise FileNotFoundError(f"Missing engines directory in VITS2 release: {engines_root}")
    candidates = sorted(p.name for p in engines_root.iterdir() if p.is_dir())
    if len(candidates) != 1 or candidates[0] not in SUPPORTED_FAMILIES:
        raise ValueError(
            f"Cannot infer VITS2 family from {engines_root} (found {candidates}); pass --family"
        )
    return candidates[0]


def verify_bundle(root: Path, *, family: str | None = None) -> None:
    target = family or _detect_family(root)
    if target not in SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported VITS2 family {target!r}; expected one of {SUPPORTED_FAMILIES}")
    engine_dir = root / "engines" / target
    required = [
        root / "config.json",
        root / "frontend_data/external_lexicon.json",
        root / "nltk_data/corpora/cmudict/cmudict",
        root / "nltk_data/taggers/averaged_perceptron_tagger_eng/averaged_perceptron_tagger_eng.weights.json",
        root / "tn_cache/tn_manifest.json",
        root / "tn_cache/zh_tn_tagger.fst",
        root / "tn_cache/zh_tn_verbalizer.fst",
        engine_dir / "manifest.json",
        *(engine_dir / f"{name}.plan" for name in MODEL_NAMES),
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing VITS2 release file: {path}")

    files = release_files(root)
    manifest_path = root / CHECKSUMS
    if manifest_path.is_symlink():
        raise ValueError(f"VITS2 checksum manifest is a symlink: {manifest_path}")
    checksums = manifest_path.read_text().splitlines()
    actual = [f"{sha256(path)}  {path.relative_to(root)}" for path in files]
    if sorted(checksums) != sorted(actual):
        raise ValueError(f"VITS2 bundle checksum or file list mismatch: {root}")
    manifest = json.loads((engine_dir / "manifest.json").read_text())
    # Both dos70 (10.13.1) and jp71 (10.13.3) currently ship TensorRT 10.13.x;
    # update this check alongside model_downloader.py if a 10.14+ line is added.
    if (
        manifest.get("target") != target
        or not str(manifest.get("trtexec_version", "")).startswith("10.13.")
    ):
        raise ValueError(f"VITS2 engines must target {target!r} with TensorRT 10.13")
    for name in MODEL_NAMES:
        path = engine_dir / f"{name}.plan"
        entry = manifest["engines"][name]
        if (
            entry["file"] != path.name
            or entry["bytes"] != path.stat().st_size
            or entry["sha256"] != sha256(path)
        ):
            raise ValueError(f"VITS2 engine manifest does not match {path}")


def compile_release(
    onnx_release: Path,
    frontend_release: Path,
    output: Path,
    *,
    family: str,
    opt_level: int = 3,
) -> None:
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported VITS2 family {family!r}; expected one of {SUPPORTED_FAMILIES}")
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from build_engine import build_engine

    for candidate in (Path(__file__).resolve().parents[1], Path("/work")):
        if (candidate / "plugins").is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    from plugins.vits2_tts_trt.runtime.backends.trt_cuda_session import CudaRuntime
    from plugins.vits2_tts_trt.runtime.backends.trt_numpy_tts_engine import DEFAULT_MAX_ENGINE_BYTES

    onnx_dir = onnx_release / "onnx"
    source = json.loads((onnx_dir / "onnx_manifest.json").read_text())["models"]
    for name in MODEL_NAMES:
        entry = source[name]
        path = onnx_dir / f"{name}.fp32.onnx"
        if entry["file"] != path.name or entry["sha256"] != sha256(path):
            raise ValueError(f"Source VITS2 ONNX checksum mismatch: {path}")

    # Preserve the published v6 text, flow and chunked decoder limits.
    text = (1, 128, 256)
    frames = (16, 512, 2048)
    decoder_frames = (16, 384, 384)
    profiles = {
        "encoder_duration": {name: [(1, n) for n in text] for name in ("x", "tone", "language")},
        "flow": {"z_p": [(1, 256, n) for n in frames], "y_mask": [(1, 1, n) for n in frames]},
        "decoder": {"z": [(1, 256, n) for n in decoder_frames]},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"VITS2 build output already exists: {output}")
    with TemporaryDirectory(dir=output.parent) as directory:
        root = Path(directory) / "vits2"
        engine_dir = root / "engines" / family
        engine_dir.mkdir(parents=True)
        for name in FRONTEND_FILES:
            source_path = frontend_release / name
            if source_path.is_dir():
                shutil.copytree(source_path, root / name)
            else:
                shutil.copy2(source_path, root / name)
        engines = {}
        for name in MODEL_NAMES:
            plan = engine_dir / f"{name}.plan"
            version = build_engine(
                onnx_dir / f"{name}.fp32.onnx",
                plan,
                input_profiles=profiles[name],
                opt_level=opt_level,
            )
            engines[name] = {
                "file": plan.name,
                "bytes": plan.stat().st_size,
                "sha256": sha256(plan),
            }
        total = sum(entry["bytes"] for entry in engines.values())
        if total > DEFAULT_MAX_ENGINE_BYTES:
            raise ValueError(f"VITS2 engines exceed the {DEFAULT_MAX_ENGINE_BYTES}-byte runtime budget")
        manifest = {
            "schema_version": 1,
            "target": family,
            "architecture": "aarch64",
            "compute_capability": CudaRuntime().compute_capability(),
            "trtexec_version": f"{version // 10000}.{version // 100 % 100}.{version % 100}",
            "tensorrt_major": str(version // 10000),
            "profiles": {
                "text": "1,128,256",
                "frames": "16,512,2048",
                "decoder_frames": "16,384,384",
            },
            "total_engine_bytes": total,
            "max_engine_bytes": DEFAULT_MAX_ENGINE_BYTES,
            "engines": engines,
        }
        (engine_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (root / CHECKSUMS).write_text(
            "".join(
                f"{sha256(path)}  {path.relative_to(root)}\n"
                for path in release_files(root)
            )
        )
        verify_bundle(root, family=family)
        root.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("build")
    build.add_argument("--family", choices=SUPPORTED_FAMILIES, required=True)
    build.add_argument("onnx_release", type=Path)
    build.add_argument("frontend_release", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--opt-level", type=int, default=3)
    verify = commands.add_parser("verify")
    verify.add_argument("--family", choices=SUPPORTED_FAMILIES, default=None)
    verify.add_argument("bundle", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        compile_release(
            args.onnx_release,
            args.frontend_release,
            args.output,
            family=args.family,
            opt_level=args.opt_level,
        )
    else:
        verify_bundle(args.bundle, family=args.family)


if __name__ == "__main__":
    main()
