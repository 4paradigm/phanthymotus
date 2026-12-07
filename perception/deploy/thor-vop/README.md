# A3 Thor Perception

This target packages the existing Perception service for the A3 ADU with Ubuntu 24.04 ARM64, ROS Jazzy, CUDA 12.8 and TensorRT 10.13. The initial configuration enables CPU SenseVoice ASR and TensorRT VOP. ASR requires ROS `audio_msgs/msg/AudioChunk` messages with mono 16 kHz signed 16-bit little-endian PCM and `format` set to `audio/pcm-16k`. Each message must carry at least 1,024 bytes of PCM. The VAD silently discards smaller chunks. See [Audio Requirements for ASR](../../README.md#audio-requirements-for-asr).

## Build

Run on Linux ARM64 with Docker, the board's ROS Jazzy installation and `colcon`. Pass the model bundle directory to `--models-dir`. The reference ADU staged it at `/agibot/phanthy-perception-vop/models`. The build verifies the five staged files against [`models.sha256`](models.sha256), embeds them, builds the Jazzy `AudioChunk` overlay, and embeds the service definition.

| Staged files | Source | Size |
| --- | --- | ---: |
| `yoloe-26s-seg.engine` and `vocab.json` | YOLOE 26s segmentation weights (`yoloe-26s-seg.pt`), exported by `export_onnx.py` with the Perception vocabulary and compiled on Thor with TensorRT 10.13 by `build_engine.py` | 22.3 MiB |
| `sherpa-onnx/sensevoice/model.int8.onnx` and `tokens.txt` in the same directory | Sherpa-ONNX `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17` bundle | 228.5 MiB |
| `sherpa-onnx/vad/silero_vad.onnx` | Perception's Silero VAD asset pinned by SHA-256 in the manifest | 0.6 MiB |

The five files total 251.4 MiB (263,627,986 bytes). Docker reported 2.23 GiB (2,389,354,179 bytes) for the reference A3 Thor image built at `f0a4433`. This is the local image size reported by `docker image inspect`, which differs from the compressed registry transfer size. The release embeds the exact engine, vocabulary and ASR models so the deployed service can start from a single image without downloading models or depending on a separately staged model directory. The build copies only the manifest entries and uses the ADU's mounted CUDA and TensorRT libraries.

```sh
./deploy/build_perception.sh --target a3-thor \
  --models-dir /agibot/a3-perception-models \
  --work-dir /agibot/a3-perception-build
```

Use `--image REGISTRY/NAMESPACE/perception:TAG --push` on an authorized builder to publish the same image. The Resource Center entry can be registered with `--register` once the `a3-thor` architecture is supported there and `RESOURCE_CENTER_API_KEY` is available. Agent Core can report that architecture with its existing `ACC_ARCH=a3-thor` setting on this platform.

## Deploy and verify

Agent Core reads `/deploy/service.yml` from the image. The service sets `ROS_DOMAIN_ID=42` and points Fast DDS to the host's mounted loopback profile through `FASTRTPS_DEFAULT_PROFILES_FILE`. It uses the A3's NVIDIA runtime. For standalone Compose testing, wrap the service fragment under `services`, replace `__IMAGE__` with the release image reference, and start the `perception` service.

In the canvas, connect the desired microphone card to ASR and chest D457 RGB to VOP. The current A3 Driver exposes the selected HAL microphone through `/agibot_a3/mic/audio`. To test via MCP on the ADU, run the following from this directory.

```sh
python3 start_asr.py --topic /agibot_a3/mic/audio --instance a3-mic-asr
python3 start_vop.py
```
