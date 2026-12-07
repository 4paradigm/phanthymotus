"""Compile a fixed-shape VOP ONNX model with the Thor's native TensorRT."""

import argparse
import ctypes
import json
from pathlib import Path

import tensorrt as trt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("vocab", type=Path)
    parser.add_argument("engine", type=Path)
    args = parser.parse_args()

    vocab = json.loads(args.vocab.read_text())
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
    if not onnx_parser.parse_from_file(str(args.onnx)):
        diagnostics = "\n".join(str(onnx_parser.get_error(i))
                                for i in range(onnx_parser.num_errors))
        raise RuntimeError(f"ONNX parsing failed:\n{diagnostics}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 768 * 1024 * 1024)
    config.builder_optimization_level = 2
    config.set_flag(trt.BuilderFlag.FP16)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT did not generate an engine")

    metadata = json.dumps({"task": "segment", "names": vocab["classes"],
                           "imgsz": [vocab["imgsz"], vocab["imgsz"]]}).encode()
    temporary = args.engine.with_suffix(".engine.tmp")
    with temporary.open("wb") as stream:
        stream.write(len(metadata).to_bytes(4, "little"))
        stream.write(metadata)
        stream.write(bytes(plan))
    temporary.replace(args.engine)
    print(f"Engine written: {args.engine} ({args.engine.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
