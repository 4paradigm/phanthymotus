#!/usr/bin/env python3
"""Load the deployed CPU model and check it against a photo of the test target."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--expect", required=True, help="Expected label, e.g. chair.")
    parser.add_argument("--confidence", type=float, default=0.3)
    args = parser.parse_args()
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")

    try:
        import cv2
        from plugins.vision_onnx import OnnxDetectionSession
        from plugins.vision_runtime import decode_detections
        from utils.model_downloader import verify_vop_onnx_bundle

        verify_vop_onnx_bundle(str(args.model))
        vocab_path = args.model.with_name("vocab.json")
        metadata = json.loads(vocab_path.read_text(encoding="utf-8"))
        classes = metadata["classes"]
        if not isinstance(classes, list) or args.expect not in classes:
            parser.error(f"{args.expect!r} is not in {vocab_path}")
        if metadata.get("model") != args.model.stem:
            parser.error(f"{vocab_path} does not describe {args.model.name}")

        frame = cv2.imread(str(args.image))
        if frame is None:
            parser.error(f"Could not decode {args.image}")
        model = OnnxDetectionSession(str(args.model), class_names=classes,
                                     providers=["CPUExecutionProvider"])
        try:
            started = time.perf_counter()
            outputs, geometry = model.infer(frame)
            boxes, scores, detected = decode_detections(outputs, geometry, args.confidence)
            inference_ms = (time.perf_counter() - started) * 1000
        finally:
            model.close()
    except Exception as exc:
        parser.exit(1, f"ONNX preflight error: {exc}\n")

    objects = [
        {"name": classes[int(label)], "score": round(float(score), 3),
         "bbox": [round(float(value), 1) for value in box]}
        for box, score, label in zip(boxes, scores, detected) if 0 <= label < len(classes)
    ]
    found = any(obj["name"] == args.expect for obj in objects)
    print(json.dumps({
        "ok": found,
        "expected": args.expect,
        "inference_and_decode_ms": round(inference_ms, 1),
        "objects": objects,
    }, ensure_ascii=False))
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())
