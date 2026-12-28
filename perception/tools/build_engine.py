"""Compile Perception ONNX models with native TensorRT 10.x (JetPack 7.1 / DRIVE OS 7)."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import tensorrt as trt


OCR_PROFILES = {
    "det": ((1, 3, 32, 32), (1, 3, 736, 736), (1, 3, 1600, 1600)),
    "rec": ((1, 3, 48, 320), (4, 3, 48, 320), (8, 3, 48, 2048)),
    "cls": ((1, 3, 48, 192), (4, 3, 48, 192), (8, 3, 48, 192)),
}


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_engine(
    onnx: Path,
    engine: Path,
    *,
    profile=None,
    input_profiles=None,
    metadata=None,
    opt_level: int = 2,
    workspace_mb: int = 768,
    hardware_compatible: bool = False,
    expect_trt: str = "10.13",
):
    library = ctypes.CDLL("libnvinfer.so.10")
    library.getInferLibVersion.restype = ctypes.c_int32
    native_version = library.getInferLibVersion()
    actual_minor = f"{native_version // 10000}.{native_version // 100 % 100}"
    if expect_trt and actual_minor != expect_trt:
        raise RuntimeError(
            f"Expected native TensorRT {expect_trt}.x, got {native_version} ({actual_minor})"
        )
    print(f"Native TensorRT {native_version}, bindings {trt.__version__}", flush=True)

    logger = trt.Logger(trt.Logger.INFO)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network()
    onnx_parser = trt.OnnxParser(network, logger)
    if not onnx_parser.parse_from_file(str(onnx)):
        diagnostics = "\n".join(
            str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors)
        )
        raise RuntimeError(f"ONNX parsing failed:\n{diagnostics}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, int(workspace_mb) * 1024 * 1024
    )
    config.builder_optimization_level = int(opt_level)
    config.set_flag(trt.BuilderFlag.FP16)
    if hardware_compatible:
        level = getattr(trt, "HardwareCompatibilityLevel", None)
        if level is not None and hasattr(level, "AMPERE_PLUS"):
            config.hardware_compatibility_level = level.AMPERE_PLUS
        else:
            print(
                "Warning: HardwareCompatibilityLevel.AMPERE_PLUS unavailable; building native plan",
                flush=True,
            )
    if profile is not None:
        tensor = network.get_input(0)
        shapes = [
            tuple(
                actual if actual > 0 else requested
                for actual, requested in zip(tensor.shape, bound)
            )
            for bound in profile
        ]
        if any(dim < 0 for dim in tensor.shape):
            input_profiles = {tensor.name: shapes}
    if input_profiles:
        optimization = builder.create_optimization_profile()
        for name, shapes in input_profiles.items():
            if optimization.set_shape(name, *shapes) is False:
                raise ValueError(f"Invalid profile for {name}: {shapes}")
        if config.add_optimization_profile(optimization) < 0:
            raise ValueError(
                f"Could not add TensorRT profiles for {list(input_profiles)}"
            )
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT did not generate an engine")

    engine.parent.mkdir(parents=True, exist_ok=True)
    temporary = engine.with_suffix(".engine.tmp")
    with temporary.open("wb") as stream:
        if metadata is not None:
            encoded = json.dumps(metadata).encode()
            stream.write(len(encoded).to_bytes(4, "little"))
            stream.write(encoded)
        stream.write(bytes(plan))
    temporary.replace(engine)
    size = engine.stat().st_size
    digest = _sha256(engine)
    print(f"Engine written: {engine} ({size} bytes, sha256={digest})", flush=True)
    return native_version


def _parse_profile(spec: str):
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(
            f"--profile expects min:opt:max (e.g. 1x3x256x256:1x3x256x256:4x3x256x256), got {spec!r}"
        )
    return tuple(tuple(int(d) for d in part.split("x")) for part in parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("vocab", type=Path, nargs="?")
    parser.add_argument("engine", type=Path)
    parser.add_argument("--ocr-profile", choices=OCR_PROFILES)
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Custom dynamic input profile min:opt:max, e.g. 1x3x256x256:1x3x256x256:4x3x256x256",
    )
    parser.add_argument(
        "--opt-level",
        type=int,
        default=2,
        help="TensorRT builder_optimization_level (default: 2; use 3 for ST-GCN++ / VITS2)",
    )
    parser.add_argument("--workspace-mb", type=int, default=768)
    parser.add_argument(
        "--hardware-compatible",
        action="store_true",
        help="Enable AMPERE_PLUS hardware compatibility for cross-SKU portability",
    )
    parser.add_argument(
        "--expect-trt",
        type=str,
        default="10.13",
        help="Required native TensorRT major.minor (default: 10.13; matches dos70 & jp71 bundles)",
    )
    args = parser.parse_args()
    metadata = None
    if args.vocab is not None:
        vocab = json.loads(args.vocab.read_text())
        metadata = {
            "task": "segment",
            "names": vocab["classes"],
            "imgsz": [vocab["imgsz"], vocab["imgsz"]],
        }
    profile = _parse_profile(args.profile) if args.profile else OCR_PROFILES.get(args.ocr_profile)
    build_engine(
        args.onnx,
        args.engine,
        profile=profile,
        metadata=metadata,
        opt_level=args.opt_level,
        workspace_mb=args.workspace_mb,
        hardware_compatible=args.hardware_compatible,
        expect_trt=args.expect_trt,
    )


if __name__ == "__main__":
    main()
