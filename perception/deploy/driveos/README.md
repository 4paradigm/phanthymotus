# Perception on NVIDIA DRIVE OS 7 (Thor) — `driveos-7`

The AgiBot A3's ADU is a Thor running **DRIVE OS 7.0**, not JetPack: Ubuntu 24.04,
Python 3.12, CUDA 12.8, TensorRT 10.13.1, kernel `6.1.x-rt-tegra`. Same chip as
the JetPack 7 Thor, but a different CUDA and TensorRT, so neither line's images
or engines run on the other. It is its own platform line end to end:

| | JetPack lines | DRIVE OS line |
|---|---|---|
| base image | `jetson-base:jp*-torch` | `driveos-base:dos70-jazzy` (`deploy/prepare_driveos_base.sh`) |
| Dockerfile | `perception/Dockerfile.jetson` | `perception/Dockerfile.driveos` |
| build | `build_perception.sh --jp-version 6.1` | `build_perception.sh --driveos-version 7.0` |
| image tag | `release.<date>.<sha>-jetson-jp6.1` | `release.<date>.<sha>-driveos7.0` |
| `acc_arch` (resource-center) | `jetson-jp6` | `driveos-7` |
| engine family (`model_downloader`) | `jp61` / `jp511` | `dos70` |

agent-core reports `driveos-7` on a `6.1.x-tegra` kernel (`agent-core/src/hostarch.py`),
and `utils/tensorrt_runtime.py` picks the `dos70` engine family on the same signal —
TensorRT's major (10) alone would hand it Orin plans.

## What runs where

| Card | DRIVE OS 7 |
|---|---|
| asr, face_recognition, speaker_recognition | CPU (no CUDA sherpa-onnx for cp312 on CUDA 12.8) |
| tts | CPU Matcha (default), MMS Thai, Kokoro INT8. VITS2 and the Kokoro TensorRT voices once a `dos70` bundle exists |
| vop, visual_depth, pose, ocr | TensorRT, `dos70` engine bundles fetched from COS at runtime |
| pose actions | `rules` (the learned classifier has no `dos70` engine) |
| soundevent | LiteRT (no `tflite_runtime` wheel for cp312 aarch64) |
| everything else | same as the JetPack lines |

## Building the base image

CUDA and TensorRT come from a DRIVE OS host, because the PyPI and NVIDIA apt
builds are SBSA, not the Tegra builds DRIVE OS ships. The capture the current
base was built from is pinned in `prepare_driveos_base.sh` (`RUNTIME_URL` +
`RUNTIME_SHA256`, on COS like the engines), so rebuilding needs no ADU:

```bash
# on a build host with deploy/.env
./deploy/prepare_driveos_base.sh build --mirror tencent
```

For a new DRIVE OS release, capture on the ADU first, upload the tarball next
to the current one under `public/driveos/`, and update both pins in the commit
that rebuilds the base:

```bash
# on the ADU (read-only)
./deploy/prepare_driveos_base.sh capture --out /tmp/driveos70-runtime.tar.gz
./deploy/prepare_driveos_base.sh build --runtime /tmp/driveos70-runtime.tar.gz
```

## Compiling engines — the `dos70` bundles

Engines are compiled on a DRIVE OS 7 host with its native TensorRT 10.13 and
uploaded to COS; the image never compiles anything. The tools are in `tools/`
(from phanthymotus #463, which verified each of them on the A3 ADU):

| Bundle | ONNX | Command |
|---|---|---|
| VOP | `export_onnx.py <perception> yoloe-26s-seg.pt` → ONNX + `vocab.json` | `build_engine.py in.onnx vocab.json yoloe-26s-seg.engine` |
| depth | Ultralytics 8.4.230 `yolo26n-depth.pt`, 640×640, batch 1, opset 17 | `build_engine.py in.onnx yolo26n-depth.engine` |
| pose | same, `yolo26s-pose.pt` | `build_engine.py in.onnx yolo26s-pose.engine` |
| OCR | `PP-OCRv6_{det,rec}_small.onnx` and `ch_ppocr_mobile_v2.0_cls_mobile.onnx` from the rapidocr 3.9.1 wheel; run `prepare_ocr_classifier.py legacy.onnx cls.onnx` on the classifier first (its anonymous `?` axes make TensorRT treat them as equal) | `build_engine.py in.onnx {det,rec,cls}.engine --ocr-profile {det,rec,cls}` |
| VITS2 | the shared VITS2 v6 ONNX release + the jp61 frontend archive | `build_vits2_models.py build ONNX FRONTEND OUT` then `verify OUT` |

Building needs `libnvinfer_builder_resource.so.10.13.1`, which the image does not
carry (it only deserializes). Run the tools in the perception container on the
ADU with it bind-mounted:

```bash
docker run --rm --runtime nvidia --cap-add SYS_NICE \
  -v /usr/lib/aarch64-linux-gnu/libnvinfer_builder_resource.so.10.13.1:/usr/lib/aarch64-linux-gnu/libnvinfer_builder_resource.so.10.13.1:ro \
  -v "$PWD:/work/build" <perception-driveos-image> \
  python3 /work/build/tools/build_engine.py ...
```

Then upload each bundle under the same COS layout as the JetPack ones
(`.../<model>/tensorrt-dos70-trt10.13-thor-<size>/`) and add a `"dos70"` row with
its size and SHA256 to the bundle table in `utils/model_downloader.py`
(`VOP_MODEL_BUNDLES`, `DEPTH_MODEL_BUNDLES`, `POSE_MODEL_BUNDLES`,
`OCR_MODEL_BUNDLES`, `VITS2_MODEL_ARCHIVES`). Until a card's row exists it reports
`No model bundle for TensorRT family dos70` — loudly, at start, rather than loading
an Orin plan.

Record the SHA256 of each engine as you build it. A rebuild of the same ONNX
produces a different file, so the pinned hash names one specific build.

## Deploying

The image ships `/deploy/service.yml`. It is the shared perception fragment plus
`cap_add: [SYS_NICE]` (CUDA init fails without it under the default seccomp
profile on DRIVE OS 7), with no host library mounts. For a throwaway test on the
ADU use `run-pr-image.sh <image>`, as on any other machine.
