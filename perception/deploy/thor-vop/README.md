# A3 Thor Perception

This target packages the existing Perception service for the A3 ADU with Ubuntu 24.04 ARM64, ROS Jazzy, CUDA 12.8 and TensorRT 10.13. The initial configuration enables CPU SenseVoice ASR and TensorRT VOP. ASR accepts any ROS `audio_msgs/msg/AudioChunk` stream carrying mono 16 kHz PCM.

## Build

Run on Linux ARM64 with Docker, the board's ROS Jazzy installation and `colcon`. Supply the release model directory with the exact files listed in `models.sha256`. The validated VOP engine was built on Thor with `export_onnx.py` and `build_engine.py`. The ASR and VAD files are the SenseVoice Small INT8 and Silero bundles used by Perception. The build verifies and embeds all five files, builds the Jazzy `AudioChunk` overlay, and embeds the service definition.

```sh
./deploy/build_perception.sh --target a3-thor \
  --models-dir /agibot/a3-perception-models \
  --work-dir /agibot/a3-perception-build
```

Use `--image REGISTRY/NAMESPACE/perception:TAG --push` on an authorized builder to publish the same image. The Resource Center entry can be registered with `--register` once the `a3-thor` architecture is supported there and `RESOURCE_CENTER_API_KEY` is available. Agent Core can report that architecture with its existing `ACC_ARCH=a3-thor` setting on this platform.

## Deploy and verify

Agent Core reads `/deploy/service.yml` from the image. The service uses host ROS Domain 42 and the A3's NVIDIA runtime. The release image carries its own model files. For standalone Compose testing, wrap the service fragment under `services`, replace `__IMAGE__` with the release image reference, and start the `perception` service.

In the canvas, connect the desired microphone card to ASR and chest D457 RGB to VOP. The current A3 Driver exposes the selected HAL microphone through `/agibot_a3/mic/audio`. To test via MCP on the ADU, run the following from this directory.

```sh
python3 start_asr.py --topic /agibot_a3/mic/audio --instance a3-mic-asr
python3 start_vop.py
```
