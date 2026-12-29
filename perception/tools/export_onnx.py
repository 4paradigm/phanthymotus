"""Export the existing VOP vocabulary to a fixed-size, NMS-free ONNX model."""

import argparse
import json
import sys
from pathlib import Path

import onnx
import torch
from ultralytics import YOLOE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from export_vision_engines import vocabulary

    torch.set_num_threads(4)
    classes = vocabulary()
    model = YOLOE(str(args.weights))
    model.set_classes(classes, model.get_text_pe(classes))
    onnx_path = Path(
        model.export(
            format="onnx",
            imgsz=640,
            nms=False,
            batch=1,
            dynamic=False,
            opset=17,
            simplify=False,
            device="cpu",
        )
    )
    graph = onnx.load(onnx_path)
    onnx.checker.check_model(graph)
    vocab = {"model": "yoloe-26s-seg", "imgsz": 640, "classes": classes}
    onnx_path.with_name("vocab.json").write_text(json.dumps(vocab, indent=2) + "\n")
    print(f"Exported {onnx_path} with {len(classes)} frozen classes")


if __name__ == "__main__":
    main()
