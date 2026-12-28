# Perception on NVIDIA DRIVE OS 7 (Thor) — `driveos-7`

The AgiBot A3's ADU is a Thor running **DRIVE OS 7.0**, not JetPack: Ubuntu 24.04,
Python 3.12, CUDA 12.8, TensorRT 10.13.1, kernel `6.1.x-rt-tegra`. Same chip as
the JetPack 7 Thor, but a different CUDA and TensorRT, so neither line's images
or engines run on the other. It is its own platform line end to end:

| | JetPack lines | DRIVE OS line |
|---|---|---|
| base image | `jetson-base:jp*-torch` | `driveos-base:dos70-jazzy-r2` (`deploy/prepare_driveos_base.sh`; r2 adds cuDNN/cuFFT) |
| Dockerfile | `perception/Dockerfile.jetson` | `perception/Dockerfile.jazzy` (`LINE=driveos`) |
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
| face_recognition | GPU (`auto`): onnxruntime-gpu built for sm_101 — scrfd 316 → 17 ms, edgeface 58 → 9 ms |
| tts | GPU (`gpu`): phanthyvoice-multi (default), Matcha, VITS2 (TensorRT `dos70` release, RTF 0.02), MMS Thai, Kokoro (fp32 on GPU). First audio mms-th 1760 → 334 ms, kokoro 5611 → 871 ms, matcha ~300 ms either way. phanthyvoice-multi / phanthyvoice-zh-en on ONNX Runtime CUDA, not TensorRT (`dos70` archive = the ONNX release; TRT 10.13.1 cannot build two of its three stages), RTF ~0.2 with the frontend, ASR reads zh/en/ja back verbatim |
| asr, speaker_recognition | CPU: the int8 models are slower on the GPU (SenseVoice 212 vs 441 ms) |
| vop, visual_depth, pose, ocr | TensorRT, `dos70` engine bundles fetched from COS at runtime |
| soundevent | LiteRT (no `tflite_runtime` wheel for cp312 aarch64) |
| everything else | same as the JetPack lines |

## Building the base image

Once per DRIVE OS release. CUDA and TensorRT come from a DRIVE OS host, because
the PyPI and NVIDIA apt builds are SBSA, not the Tegra builds DRIVE OS ships:

```bash
# on the ADU (read-only)
./deploy/prepare_driveos_base.sh capture --out /tmp/driveos70-runtime.tar.gz
# on a build host with deploy/.env
./deploy/prepare_driveos_base.sh build --runtime driveos70-runtime.tar.gz --mirror tencent
```

Keep the capture tarball on COS beside the image: it is the base's only input
that is not on the internet.

## Compiling engines — the `dos70` bundles

Engines are compiled on a DRIVE OS 7 host with its native TensorRT 10.13 and
uploaded to COS; the image never compiles anything. The shared tools live in
`perception/tools/` (originally verified on the A3 ADU in phanthymotus #463):

| Bundle | ONNX | Command |
|---|---|---|
| VOP | `perception/tools/export_onnx.py yoloe-26s-seg.pt` → ONNX + `vocab.json` | `perception/tools/build_engine.py in.onnx vocab.json yoloe-26s-seg.engine` |
| depth | Ultralytics 8.4.230 `yolo26n-depth.pt`, 640×640, batch 1, opset 17 | `perception/tools/build_engine.py in.onnx yolo26n-depth.engine` |
| pose | same, `yolo26s-pose.pt` | `perception/tools/build_engine.py in.onnx yolo26s-pose.engine` |
| OCR | `PP-OCRv6_{det,rec}_small.onnx` and `ch_ppocr_mobile_v2.0_cls_mobile.onnx` from the rapidocr 3.9.1 wheel; run `perception/tools/prepare_ocr_classifier.py legacy.onnx cls.onnx` on the classifier first (its anonymous `?` axes make TensorRT treat them as equal) | `perception/tools/build_engine.py in.onnx {det,rec,cls}.engine --ocr-profile {det,rec,cls}` |
| VITS2 | the shared VITS2 v6 ONNX release + the jp61 frontend archive | `perception/tools/build_vits2_models.py build --family dos70 ONNX FRONTEND OUT` then `verify OUT` |

Building needs `libnvinfer_builder_resource.so.10.13.1`, which the image does not
carry (it only deserializes). Run the tools in the perception container on the
ADU with it bind-mounted:

```bash
docker run --rm --runtime nvidia --cap-add SYS_NICE \
  -v /usr/lib/aarch64-linux-gnu/libnvinfer_builder_resource.so.10.13.1:/usr/lib/aarch64-linux-gnu/libnvinfer_builder_resource.so.10.13.1:ro \
  -v "$PWD:/work/build" <perception-driveos-image> \
  python3 /work/build/perception/tools/build_engine.py ...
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
