"""Compile Perception ONNX models with the Thor's native TensorRT."""

import argparse
import ctypes
import json
from pathlib import Path

import tensorrt as trt


OCR_PROFILES = {
    "det": ((1, 3, 32, 32), (1, 3, 736, 736), (1, 3, 1600, 1600)),
    "rec": ((1, 3, 48, 320), (4, 3, 48, 320), (8, 3, 48, 2048)),
    "cls": ((1, 3, 48, 192), (4, 3, 48, 192), (8, 3, 48, 192)),
}


def build_engine(onnx: Path, engine: Path, *, profile=None, metadata=None):
    library = ctypes.CDLL("libnvinfer.so.10")
    library.getInferLibVersion.restype = ctypes.c_int32
    native_version = library.getInferLibVersion()
    if native_version // 100 != 1013:
        raise RuntimeError(f"Expected native TensorRT 10.13, got {native_version}")
    print(f"Native TensorRT {native_version}, bindings {trt.__version__}", flush=True)

    logger = trt.Logger(trt.Logger.INFO)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network()
    onnx_parser = trt.OnnxParser(network, logger)
    if not onnx_parser.parse_from_file(str(onnx)):
        diagnostics = "\n".join(str(onnx_parser.get_error(i))
                                for i in range(onnx_parser.num_errors))
        raise RuntimeError(f"ONNX parsing failed:\n{diagnostics}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 768 * 1024 * 1024)
    config.builder_optimization_level = 2
    config.set_flag(trt.BuilderFlag.FP16)
    if profile is not None:
        tensor = network.get_input(0)
        # Some Paddle exports use the same literal "?" placeholder for
        # independent dimensions. TensorRT treats identical names as equal.
        for axis in range(len(tensor.shape)):
            if tensor.get_dimension_name(axis) == "?":
                tensor.set_dimension_name(axis, f"{tensor.name}_axis_{axis}")
        shapes = [
            tuple(actual if actual > 0 else requested
                  for actual, requested in zip(tensor.shape, bound))
            for bound in profile
        ]
        if any(dim < 0 for dim in tensor.shape):
            optimization = builder.create_optimization_profile()
            if optimization.set_shape(tensor.name, *shapes) is False:
                raise ValueError(f"Invalid profile for {tensor.name}: {shapes}")
            if config.add_optimization_profile(optimization) < 0:
                raise ValueError(f"Could not add profile for {tensor.name}: {shapes}")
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
    print(f"Engine written: {engine} ({engine.stat().st_size} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("vocab", type=Path, nargs="?")
    parser.add_argument("engine", type=Path)
    parser.add_argument("--ocr-profile", choices=OCR_PROFILES)
    args = parser.parse_args()
    metadata = None
    if args.vocab is not None:
        vocab = json.loads(args.vocab.read_text())
        metadata = {"task": "segment", "names": vocab["classes"],
                    "imgsz": [vocab["imgsz"], vocab["imgsz"]]}
    build_engine(args.onnx, args.engine, profile=OCR_PROFILES.get(args.ocr_profile),
                 metadata=metadata)


if __name__ == "__main__":
    main()
