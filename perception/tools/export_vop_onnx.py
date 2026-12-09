#!/usr/bin/env python3
"""Export the vop model to ONNX for the A3 Thor CPU fallback.

Run this on any machine with `ultralytics` and internet access to fetch the
weights. The resulting `.onnx` and `vocab.json` are portable; copy them to the
A3 host and point `VOP_MODEL_DIR` / `plugins.vop.model` at them.

    python3 perception/tools/export_vop_onnx.py --out ./vop-onnx
    python3 perception/tools/export_vop_onnx.py --weights yolov8n.pt --out ./vop-onnx

The default YOLOE export preserves the open-vocabulary class list. A COCO YOLO
export (`yolov8n.pt`) is smaller and faster on CPU, and still detects `chair`,
`person`, and the other 78 COCO classes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

from export_vision_engines import COCO_80, vocabulary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yoloe-26s-seg.pt")
    parser.add_argument("--out", default="./vop-onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.weights))[0]
    is_yoloe = "yoloe" in stem.lower()
    classes = vocabulary() if is_yoloe else COCO_80

    if is_yoloe:
        from ultralytics import YOLOE

        model = YOLOE(args.weights)
        try:
            model.set_classes(classes)
        except TypeError:
            model.set_classes(classes, model.get_text_pe(classes))
    else:
        from ultralytics import YOLO

        model = YOLO(args.weights)

    export_kwargs = dict(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=True,
    )
    if is_yoloe:
        export_kwargs["nms"] = False
    exported = model.export(**export_kwargs)
    target = os.path.join(args.out, f"{stem}.onnx")
    shutil.move(str(exported), target)

    vocab_path = os.path.join(args.out, "vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as handle:
        json.dump(
            {"model": stem, "imgsz": args.imgsz, "classes": classes},
            handle,
            ensure_ascii=False,
            indent=1,
        )

    print(f"[export] model: {target}")
    print(f"[export] vocab: {vocab_path} ({len(classes)} classes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
