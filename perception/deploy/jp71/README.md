# Perception & ActuCore on NVIDIA JetPack 7.1 (Thor) — `jetson-jp7.1`

NVIDIA JetPack 7.1 (L4T R38.x on Jetson Thor) runs **Ubuntu 24.04**, **Python 3.12**,
**ROS 2 Jazzy**, **CUDA 13.0**, **cuDNN 9**, **TensorRT 10.13**, kernel `6.8.x-tegra`.
It is distinct from both JetPack 5/6 (Orin, ROS Humble,
cp38/cp310) and DRIVE OS 7 (Thor, CUDA 12.8, kernel `6.1.x-tegra`), so it ships its
own self-contained platform line:

| | JetPack 5.11 / 6.1 | DRIVE OS 7.0 | JetPack 7.1 |
|---|---|---|---|
| base image | `jetson-base:jp*-torch` | `driveos-base:dos70-jazzy-r2` | `jetson-base:jp71-jazzy` (`deploy/prepare_jp71_base.sh`) |
| Dockerfile | `perception/Dockerfile.jetson` | `perception/Dockerfile.jazzy` (`LINE=driveos`) | `perception/Dockerfile.jazzy` (`LINE=jp71`) |
| build | `build_perception.sh --jp-version 6.1` | `build_perception.sh --driveos-version 7.0` | `build_perception.sh --jp-version 7.1` |
| image tag | `release.<date>.<sha>-jetson-jp6.1` | `release.<date>.<sha>-driveos7.0` | `release.<date>.<sha>-jetson-jp7.1` |
| `acc_arch` (registered) | `jetson-jp5` / `jetson-jp6` | `driveos-7` | `jetson-jp7` (minor from the tag suffix) |
| engine family | `jp511` / `jp61` | `dos70` | `jp71` |

Which hosts get the image: `agent-core/src/hostarch.py` reports a `6.8.x-tegra` host as
`jetson-jp7.1` (driver `<= 580`) or `jetson-jp7.2` (newer), and resource-center
(`lib/arch.ts`) serves each the highest `-jetson-jp7.N` tag not above its own minor — so
a 7.2 host with no 7.2 image gets this one. That is safe: the image carries its own CUDA
13.0 and TensorRT 10.13, the nvidia runtime injects only the driver, and a newer driver
runs older CUDA.

Which engines it loads: `perception/utils/tensorrt_runtime.py` sees the `6.8.x-tegra`
kernel and maps **this image's** TensorRT minor to a bundle family (`10.13` → `jp71`),
refusing by name a TensorRT it has no bundle for. It never reads the host driver — a plan
is tied to the TensorRT that built it, not to the driver underneath.

## Feature Parity

Every card in `perception/config.yaml` is migrated with zero functional regressions:

| Card | JetPack 7.1 runtime |
|---|---|
| `face_recognition` | GPU (`auto`): `onnxruntime-gpu` built for CUDA 13 / `sm_110` |
| `tts` | GPU (`gpu`): `phanthyvoice-multi` (default) & `phanthyvoice-zh-en` via `KokoroORT` (verified ONNX archive, works out of the box), `matcha-zh-en` / `mms-th` / `kokoro-multi` via `sherpa-onnx` CUDA, `vits2-zh-en` via `jp71` TensorRT bundle |
| `asr`, `speaker_recognition` | CPU default (SenseVoice int8 runs faster on CPU); optional GPU ASR (`whisper-turbo-q5`) backed by the pinned `jp71` CUDA 13 worker bundle |
| `vop`, `visual_depth`, `pose`, `ocr` | TensorRT `jp71` bundles fetched from COS at runtime (`DepthART` uses the verified ONNX graph on ORT CUDA) |
| `soundevent` | LiteRT (`ai-edge-litert` cp312 aarch64) |
| `barcode`, `aruco`, `measure`, `table_db`, `stream`, `phanthy_music`, `audio_mixer`, `echo_cancellation` | Identical to JetPack 5.11 / 6.1 / DRIVE OS 7 |

## Step 1: Build and Push `jetson-base:jp71-jazzy` (Once per JetPack 7.1 release)

CUDA 13.0, cuDNN 9 and TensorRT 10.x runtime libraries (and optionally host cp312
`python3-libnvinfer` bindings) are captured once from a JetPack 7.1 Thor host so the
resulting base image is 100% self-contained and portable across every JetPack 7.1 robot
without host library or ROS bind mounts:

```bash
# 1) On any JetPack 7.1 (L4T R38.x) host (read-only)
./deploy/prepare_jp71_base.sh capture --out /tmp/jp71-runtime.tar.gz

# REQUIRED: archive /tmp/jp71-runtime.tar.gz on team COS at
# public/jetson-base/jp71/jp71-runtime.tar.gz so future rebuilds are
# reproducible without access to a live robot.
# Reference COS capture sha256:
#   4e50b78e4c27b9f5101f01438b0162b03220e1b76a99fb9b926afda15d2f9ef3

# 2) On a build host with deploy/.env (native arm64 or x86_64 via qemu)
./deploy/prepare_jp71_base.sh build --runtime /tmp/jp71-runtime.tar.gz --mirror tuna
```

If the capture host did not have `python3-libnvinfer` installed, pass
`--trt-bindings 'tensorrt_cu13_bindings==<ver>'` to step 2.

## Step 2: Compile CUDA 13 (`sm_110`, cp312) Wheels and Upload to Team COS

PyPI does not publish `onnxruntime-gpu` or CUDA-enabled `sherpa-onnx` wheels for
JetPack 7.1 (`aarch64`, `cp312`, CUDA 13.0, `sm_110`). Build them once on a Thor host
using `deploy/jp71-builder`, upload both wheels to COS, re-download to verify transfer
integrity, and record the verified URLs and SHA256 hashes in
`perception/deploy/jp71/requirements.cuda.lock`:

```bash
# Build compiler image on a Thor / arm64 host
docker build -t local/jp71-builder:jp71 deploy/jp71-builder

# Compile onnxruntime-gpu (CUDA 13.0, cuDNN 9, sm_110) and matched sherpa-onnx+cuda
./deploy/jp71-builder/build.sh ort    /tmp/jp71-wheels
./deploy/jp71-builder/build.sh sherpa /tmp/jp71-wheels

# Optional: compile Whisper Turbo CUDA 13 worker (sm_110)
./deploy/jp71-builder/build.sh whisper /tmp/jp71-wheels
```

Recommended team COS paths (matching `jp511`, `jp61` and `dos70` conventions):

- `public/onnxruntime/jp71/onnxruntime_gpu-<ver>-cp312-cp312-linux_aarch64.whl`
- `public/sherpa-onnx/jp71/sherpa_onnx-1.13.6+cuda-cp312-cp312-linux_aarch64.whl`
- `public/whisper-turbo/jp71-v1.8.3-<YYYYMMDD>/jp71/{bin,lib}/...` (optional)

> **Patched ORT note:** the pinned COS `onnxruntime_gpu-1.23.2` wheel is built from
> `onnxruntime` commit `a83fc4d58cb48eb68890dd689f94f28288cf2278` (`v1.23.2`) plus
> `deploy/jp71-builder/patches/ort-pad-fusion-null-shape.patch` (fixes a SIGSEGV in
> FP16 `Pad -> Cast -> Conv` fusion); `sherpa-onnx` is built from commit
> `1cb484af5e69d3c7803c1eb0b3b5ab8041e0e911` (`v1.13.6`). Before re-pinning to an
> upstream 1.23.3+ wheel, confirm whether that null-shape fix has landed upstream.

## Step 3: Build Perception & ActuCore Images

```bash
./deploy/build_perception.sh --jp-version 7.1 --mirror tuna
./deploy/build_actucore.sh   --jp-version 7.1 --mirror tuna
```

## Step 4: Compile TensorRT `jp71` Engine Bundles and Upload to COS

TensorRT serialized plans are tied to the exact TensorRT version and GPU architecture.
Compile the vision and VITS2 engines once inside the `jp71` perception container on a
JetPack 7.1 Thor host (bind-mounting the host's `libnvinfer_builder_resource.so.10.*`),
upload to COS, re-download to verify SHA256, and add `"jp71"` rows in
`perception/utils/model_downloader.py`:

| Bundle | Source ONNX | Tool command (`perception/tools/`) |
|---|---|---|
| VOP (`yoloe-26s-seg`) | `export_onnx.py yoloe-26s-seg.pt` | `build_engine.py in.onnx vocab.json yoloe-26s-seg.engine` |
| VOP (`ovdeim-m-768`) | `ovdeim-m-768-vop220-fp16safe-opset16.onnx` | `build_engine.py in.onnx ovdeim-m-768-vop220.engine` |
| Depth (`yolo26n-depth`) | `yolo26n-depth.onnx` (640×640, batch 1, opset 17) | `build_engine.py in.onnx yolo26n-depth.engine` |
| Pose (`yolo26s-pose`) | `yolo26s-pose.onnx` (640×640, batch 1, opset 17) | `build_engine.py in.onnx yolo26s-pose.engine` |
| Hand (`rtmpose-m-hand5`) | `HAND_ONNX` (`rtmpose-m-hand5-256.onnx`) | `build_engine.py in.onnx rtmpose-m-hand5.engine --profile 1x3x256x256:1x3x256x256:4x3x256x256` |
| Action (`stgcnpp-ntu60-2d`) | `stgcn_export.py` from `ACTION_CHECKPOINT` | `build_engine.py in.onnx stgcnpp-ntu60-2d.engine --opt-level 3` |
| OCR (`ppocrv6-small`) | `det`/`rec`/`cls` ONNX (`prepare_ocr_classifier.py` on `cls`) | `build_engine.py in.onnx {det,rec,cls}.engine --ocr-profile {det,rec,cls}` |
| VITS2 (`vits2-zh-en`) | VITS2 v6 fp32 ONNX + frontend archive | `build_vits2_models.py build --family jp71 ONNX FRONTEND OUT` then `verify OUT` |

> `phanthyvoice-multi`, `phanthyvoice-zh-en` and `DepthART` already have verified `"jp71"`
> ONNX rows in `perception/utils/model_downloader.py` and need no TensorRT compilation.

Example compilation invocation on a JetPack 7.1 Thor host:

```bash
BUILDER_RES="$(ls /usr/lib/aarch64-linux-gnu/libnvinfer_builder_resource.so.10* | head -1)"
docker run --rm --runtime nvidia --cap-add SYS_NICE \
  -v "${BUILDER_RES}:${BUILDER_RES}:ro" \
  -v "$PWD:/work/build" <perception-jp71-image> \
  python3 /work/build/perception/tools/build_engine.py ...
```

To run the in-container smoke test:

```bash
docker run --rm --runtime nvidia --cap-add SYS_NICE --network host \
  -e ROS_DOMAIN_ID=143 -e AGENT_CORE_URL=https://127.0.0.1:9 \
  -v /opt/embodied/models:/models -v "$PWD/perception/tools/smoke.py:/tmp/smoke.py:ro" \
  <perception-jp71-image> python3 /tmp/smoke.py --family jp71
```

Upload under `public/vision/<model>/tensorrt-jp71-trt<ver>-thor-<size>/` (and
`public/vits2-zh-en-male-16k-v6-tensorrt-jp71-trt<ver>-thor.tar.gz`) and pin the
re-downloaded sizes and SHA256 hashes in `perception/utils/model_downloader.py`.
Until a bundle's `"jp71"` row is added, that card fails closed with
`No model bundle for TensorRT family jp71`.

## Cross-Robot Portability

Because `jetson-base:jp71-jazzy` bundles ROS 2 Jazzy, CUDA 13.0 runtime, cuDNN 9 and
TensorRT 10.x, and `/deploy/service.yml` mounts **zero** host libraries, the published
`-jetson-jp7.1` image runs on **any** JetPack 7.1 (L4T R38.x) Thor robot whose host has
`nvidia-container-runtime` and `/opt/phanthy-motus/dds-local.xml` configured — and is
automatically matched by `agent-core` (`acc_arch: jetson-jp7.1`) in the deploy console.
