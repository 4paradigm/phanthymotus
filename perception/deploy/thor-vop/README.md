# A3 Thor Perception

This target packages the existing Perception service for the A3 ADU with Ubuntu 24.04 ARM64, ROS Jazzy, CUDA 12.8 and TensorRT 10.13. It enables the cards from the shared Perception configuration, including ASR, TTS, VOP, visual depth, pose, OCR, barcode, ArUco, table database, sound event detection, echo cancellation, speaker and face recognition, music, audio mixing, and measurement.

Thor defaults to CPU SenseVoice ASR, CPU Matcha TTS, CPU face and speaker recognition, TensorRT vision, and rule-based pose actions. TTS also offers the shared Thai MMS and CPU INT8 Kokoro models. Kokoro's Japanese worker uses CPU ONNX Runtime and Janome. The model-backed CPU cards use the standard Perception model downloaders. Supply `--vits2-model-dir` to add the shared Chinese/English VITS2 v6 model with engines compiled on Thor. DepthART and learned pose actions require separate Thor artifacts.

ASR requires ROS `audio_msgs/msg/AudioChunk` messages with mono 16 kHz signed 16-bit little-endian PCM and `format` set to `audio/pcm-16k`. Each message must carry at least 1,024 bytes of PCM. The VAD silently discards smaller chunks. See [Audio Requirements for ASR](../../README.md#audio-requirements-for-asr).

## Build

Run on Linux ARM64 with Docker, the board's ROS Jazzy installation and `colcon`. Pass the model bundle directory to `--models-dir`. The reference ADU staged it at `/agibot/phanthy-perception-vop/models`. The build verifies the original five files against [`models.sha256`](models.sha256), verifies the additional models against the supplied `thor.sha256`, builds the Jazzy `AudioChunk` overlay, and embeds the service definition.

| Staged files | Source | Size |
| --- | --- | ---: |
| `yoloe-26s-seg.engine` and `vocab.json` | YOLOE 26s segmentation weights (`yoloe-26s-seg.pt`), exported by `export_onnx.py` with the Perception vocabulary and compiled on Thor with TensorRT 10.13 by `build_engine.py` | 22.3 MiB |
| `sherpa-onnx/sensevoice/model.int8.onnx` and `tokens.txt` in the same directory | Sherpa-ONNX `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17` bundle | 228.5 MiB |
| `sherpa-onnx/vad/silero_vad.onnx` | Perception's Silero VAD asset pinned by SHA-256 in the manifest | 0.6 MiB |

The original five files total 251.4 MiB (263,627,986 bytes). Docker reported 2.23 GiB (2,389,354,179 bytes) for the original ASR/VOP image at `f0a4433`. The full image adds the six files below and the runtime dependencies for the new cards. Embedding the TensorRT engines and their dictionaries ties the artifacts to the release. The build copies only the manifest entries and uses the ADU's mounted CUDA and TensorRT libraries.

Compile depth, pose and OCR from ONNX on Thor with TensorRT 10.13 using `build_engine.py`. Use batch-one, fixed-size YOLO depth and pose exports. For OCR, use the PP-OCRv6 Small detector and recognizer and a compatible mobile orientation classifier, with `--ocr-profile det`, `rec` or `cls` respectively. For legacy classifier exports with anonymous shape dimensions, run `python prepare_ocr_classifier.py legacy.onnx cls.onnx` in a Conda environment containing ONNX before building the engine. Use the character dictionary that corresponds to the recognizer. From the model directory, record the compiled release files with:

```sh
sha256sum thor/depth/yolo26n-depth.engine thor/pose/yolo26s-pose.engine \
  thor/ocr/det.engine thor/ocr/rec.engine thor/ocr/cls.engine thor/ocr/keys.txt \
  > thor.sha256
```

```sh
./deploy/build_perception.sh --target a3-thor \
  --models-dir /agibot/phanthy-perception-vop/models \
  --work-dir /agibot/a3-perception-build
```

Use `--image REGISTRY/NAMESPACE/perception:TAG --push` on an authorized builder to publish the same image. The Resource Center entry can be registered with `--register` once the `a3-thor` architecture is supported there and `RESOURCE_CENTER_API_KEY` is available. Agent Core can report that architecture with its existing `ACC_ARCH=a3-thor` setting on this platform.

### VITS2

Obtain the verified VITS2 v6 ONNX release and the shared runtime release that supplies the precompiled TN graphs, lexicon and NLTK data. The detailed asset and build commands are in the [A3 build guide](../../docs/a3-thor-image-handoff.md#53-可选构建-vits2). Run `build_vits2_models.py build ONNX_RELEASE FRONTEND_RELEASE OUTPUT` on Thor with the same CUDA/TensorRT used for the vision engines. Pass `OUTPUT` as `--vits2-model-dir` when building the image. The image verifies the bundle, adds the VITS2 frontend dependencies and exposes `vits2-zh-en` on the existing TTS card. The TTS default remains Matcha.

## Deploy and verify

Agent Core reads `/deploy/service.yml` from the image. The service sets `ROS_DOMAIN_ID=42` and points Fast DDS to the host's mounted loopback profile through `FASTRTPS_DEFAULT_PROFILES_FILE`. It uses the A3's NVIDIA runtime. For standalone Compose testing, wrap the service fragment under `services`, replace `__IMAGE__` with the release image reference, and start the `perception` service.

In the canvas, connect the desired microphone card to ASR and chest D457 RGB to VOP. The current A3 Driver exposes the selected HAL microphone through `/agibot_a3/mic/audio`. To test via MCP on the ADU, run the following from this directory.

```sh
python3 start_asr.py --topic /agibot_a3/mic/audio --instance a3-mic-asr
python3 start_vop.py
```
