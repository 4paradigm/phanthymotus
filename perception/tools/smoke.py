"""In-container smoke test for Thor / Jazzy perception images (jp71 / dos70).

Starts the real PerceptionBundle from the image's merged config, checks every
enabled card registered, asserts tensorrt_family() matches the expected family
(`jp71` or `dos70`), runs one inference through each TensorRT model (unless
--skip-trt is passed during early bring-up before TRT bundles are published to
COS), and ends with a TTS synthesis. No robot I/O: run with an unused
ROS_DOMAIN_ID and an unreachable AGENT_CORE_URL.

    docker run --rm --runtime nvidia --cap-add SYS_NICE --network host \
      -e ROS_DOMAIN_ID=143 -e AGENT_CORE_URL=https://127.0.0.1:9 \
      -v /opt/embodied/models:/models -v $PWD/perception/tools/smoke.py:/tmp/smoke.py:ro \
      <perception-image> python3 /tmp/smoke.py --family jp71

Exits non-zero on the first failure.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.executors import MultiThreadedExecutor

sys.path.insert(0, "/work")
from main import PerceptionBundle  # noqa: E402
from plugins.ocr import _build_ocr_adapter  # noqa: E402
from plugins.vision_runtime import (  # noqa: E402
    VisionEngineSession,
    decode_depth,
    decode_detections,
    decode_poses,
)
from utils.model_downloader import (  # noqa: E402
    VOP_MODEL_BUNDLES,
    ensure_depth_model,
    ensure_pose_model,
    ensure_verified_bundle,
)
from utils.model_progress import fetch_status  # noqa: E402
from utils.tensorrt_runtime import tensorrt_family, tensorrt_version  # noqa: E402

SUPPORTED_FAMILIES = ("jp71", "dos70")


def step(name):
    print(f"--- {name}", flush=True)


def _cli_progress(label: str):
    progress_cb, _ = fetch_status(lambda text: print(f"  {text}", flush=True), label)
    return progress_cb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family",
        choices=SUPPORTED_FAMILIES,
        default=None,
        help="Assert tensorrt_family() resolves to this family (default: accept any of jp71, dos70)",
    )
    parser.add_argument(
        "--skip-trt",
        action="store_true",
        help="Skip TensorRT engine checks (useful before TRT bundles are uploaded to COS)",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(open(os.environ.get("CONFIG_PATH", "/work/config.yaml")))
    family = tensorrt_family()
    print("TENSORRT", tensorrt_version(), "family", family, flush=True)
    if args.family is not None:
        assert family == args.family, f"expected family {args.family!r}, got {family!r}"
    else:
        assert family in SUPPORTED_FAMILIES, f"unexpected family {family!r}"

    rclpy.init()
    executor = MultiThreadedExecutor()
    bundle = PerceptionBundle(cfg, executor)
    try:
        step("cards")
        expected = {n for n, v in cfg["plugins"].items() if v.get("enabled", True)}
        cards = {t["name"] for t in bundle.get_all_tools()}
        missing = expected - cards
        print("CARDS", len(cards), sorted(cards), flush=True)
        assert not missing, f"cards missing: {missing}"

        if not args.skip_trt:
            image = np.full((640, 640, 3), 255, np.uint8)
            cv2.putText(
                image, "TEST 123", (50, 290), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5
            )

            step("vop")
            entry = VOP_MODEL_BUNDLES["yoloe-26s-seg"][family]
            paths = ensure_verified_bundle(
                "vop/yoloe-26s-seg",
                "/models/vop/yoloe-26s-seg",
                entry["base_url"],
                entry["files"],
                progress_cb=_cli_progress("vop/yoloe-26s-seg"),
            )
            session = VisionEngineSession(paths["yoloe-26s-seg.engine"])
            try:
                t = time.monotonic()
                outputs, meta = session.infer(image)
                boxes, scores, classes = decode_detections(outputs, meta, 0.25)
                print(
                    "VOP",
                    [o.shape for o in outputs],
                    "dets",
                    len(boxes),
                    f"{(time.monotonic() - t) * 1000:.0f}ms",
                    flush=True,
                )
            finally:
                session.close()

            for kind, ensure, decode in [
                ("depth", ensure_depth_model, decode_depth),
                ("pose", ensure_pose_model, decode_poses),
            ]:
                step(kind)
                engine = next(
                    iter(ensure(f"/models/{kind}", progress_cb=_cli_progress(kind)).values())
                )
                session = VisionEngineSession(engine)
                try:
                    t = time.monotonic()
                    outputs, meta = session.infer(image)
                    result = (
                        decode(outputs, meta)
                        if kind == "depth"
                        else decode(outputs, meta, 0.3)
                    )
                    shape = getattr(result, "shape", None) or type(result).__name__
                    print(
                        "VISION",
                        kind,
                        [o.shape for o in outputs],
                        shape,
                        f"{(time.monotonic() - t) * 1000:.0f}ms",
                        flush=True,
                    )
                finally:
                    session.close()

            step("ocr")
            ocr = _build_ocr_adapter(cfg["plugins"]["ocr"])
            try:
                text = str(ocr.recognize(cv2.imencode(".jpg", image)[1].tobytes()))
                print("OCR", text[:200], flush=True)
                assert "123" in text, "OCR did not read 123"
            finally:
                ocr.close()

        step("tts")
        pcm = bundle.tts_synthesize_raw("你好，欢迎测试。")
        print("TTS PCM bytes", len(pcm or b""), flush=True)
        assert pcm, "TTS produced nothing"
        print("SMOKE OK", flush=True)
    finally:
        bundle.shutdown()
        executor.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
