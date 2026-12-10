# 智元 A3 Thor Perception 镜像构建与基础设施说明

面向自行构建 A3 Thor 镜像、审查基础设施和联调卡片的同事。本文以 2026 年 12 月 9 日的 A3 ADU 16 卡片构建和 12 月 10 日的 VITS2 真机测试为参考。

## 1. 源码与参考构建

源码从 PR #463 获取。在仓库根目录运行 `gh pr checkout 463 --repo 4paradigm/phanthymotus`，并记录实际检出的提交。构建目标为 `linux/arm64`，运行平台为智元 A3 ADU 的 NVIDIA Thor / DriveOS。自行构建时以构建脚本输出的镜像标签为准。 [PR #463](https://github.com/4paradigm/phanthymotus/pull/463)

## 2. 镜像装了什么

| 位置或组件 | 内容 |
| --- | --- |
| 基础系统 | Ubuntu Base 24.04.4 Noble ARM64，Python 3.12 |
| `/app` | Perception 服务、通用插件、模型加载逻辑和通用配置 |
| `/etc/perception/thor.yaml` | 通用配置与 Thor 覆盖合并后的实际默认配置 |
| `/opt/ros-audio` | 基于宿主 ROS 2 Jazzy 编译的 `audio_msgs` overlay，包含 `AudioChunk` 和对应类型支持 |
| `/opt/thor/python` | TensorRT 10.13.0.35 Python bindings、Sherpa-ONNX 1.13.6 CPU、ONNX Runtime 1.23.2 CPU、RapidOCR 3.9.1、ZXing 3.0.0、LiteRT 2.1.2、pyvips 3.1.0 等 |
| 系统依赖 | OpenCV 4.6 及 ArUco、FFmpeg、libvips、Pillow 和 Python 运行依赖 |
| `/models` | SenseVoice INT8、Silero VAD、VOP engine 和词表，以及单目深度、Pose、OCR 的 Thor 原生引擎 |
| `/deploy/service.yml` | 提供给部署工具的 Compose 服务片段，包括宿主挂载、DDS 环境变量、GPU 与重启策略 |
| `/usr/local/bin/perception-a3-thor` | 先加载宿主 Jazzy 和镜像中的 AudioChunk overlay，设置 Python 和共享库查找路径，再执行 `/usr/bin/python3 /app/main.py` |

CUDA 12.8、TensorRT 10.13 原生共享库和完整 ROS Jazzy 由 ADU 宿主提供。实机编译时报告的原生 TensorRT 版本为 10.13.1，编译容器额外挂载了匹配的 builder resource。日常运行读取部署片段的运行时挂载即可。

### 2.1 卡片和默认运行方式

| 卡片 ID | A3 默认能力与依赖 |
| --- | --- |
| `asr` | CPU SenseVoice Small INT8 + Silero VAD，镜像默认用 VAD 触发 |
| `tts` | 默认 CPU Matcha，也支持 MMS 泰语、Kokoro 多语种和可选的 Thor TensorRT VITS2，输出 16 kHz PCM |
| `vop` | YOLOE 26s 分割，Thor TensorRT engine 与随附词表，A3 默认 3 FPS |
| `visual_depth` | YOLO26n 单目深度，Thor TensorRT engine |
| `pose` | YOLO26s 人体关键点，Thor TensorRT engine，默认用几何规则判断动作 |
| `ocr` | PP-OCRv6 Small 检测和识别、移动端方向分类，三个 Thor TensorRT engine 及字符表 |
| `aruco`、`barcode` | OpenCV ArUco 标签检测、ZXing 二维码和条码识别 |
| `face_recognition`、`speaker_recognition` | 人脸用 CPU ONNX Runtime，声纹用 CPU Sherpa-ONNX，模型按需加载 |
| `soundevent` | YAMNet，利用 LiteRT 执行 TFLite 模型 |
| `echo_cancellation`、`audio_mixer` | 音频回声消除与混音，按画布上的音频输入关系使用 |
| `phanthy_music` | 音乐卡，依赖音乐资源服务和 FFmpeg |
| `table_db`、`measure` | 表格与附件管理，以及基于视觉检测、深度和相机信息的测量 |

Perception 的 `tts` 是音频合成处理卡。要在 A3 上出声，将其 PCM 输出接到驱动的 `speaker`。驱动的同名执行卡 `tts` 则调用 HDU 原生 `TTSService` 直接播报。

| TTS 模型 ID | A3 运行方式 | 模型缓存 |
| --- | --- | --- |
| `matcha-zh-en` | CPU Matcha + Vocos，中英合成，默认项 | `/models/sherpa-onnx/tts` |
| `mms-th` | CPU MMS Thai，使用与通用版本相同的泰语前端 | `/models/mms-th` |
| `kokoro-multi` | CPU Kokoro INT8，多语种合成，日语使用 Janome 和 CPU ONNX Runtime worker | `/models/kokoro-multi/cpu` |
| `vits2-zh-en` | 共用 VITS2 v6 中英模型，使用在 Thor 上编译的 TensorRT encoder、flow 和 decoder。通过 `--vits2-model-dir` 加入镜像 | `/models/vits2` |

四个模型复用通用 Perception 的权重。Matcha、MMS Thai 和 Kokoro 沿用原有下载逻辑，离线运行需提前缓存。VITS2 的 Thor 引擎和前端资源随镜像打包。Matcha 和 Kokoro 的中文数字、日期和单位归一化使用 Kaldifst 与模型包中的规则。画布通过 TTS 卡的 `tts_engine` 选择模型，Kokoro 通过 `tts_language` 选择语言。人脸、声纹和 YAMNet 也沿用项目原有下载逻辑。

### 2.2 内置模型及来源

| 镜像内路径 | 模型或资产来源 |
| --- | --- |
| `/models/yoloe-26s-seg.engine`、`/models/vocab.json` | YOLOE 26s Seg，导出时固定 Perception 类别词表，再在 Thor 上编译 |
| `/models/sherpa-onnx/sensevoice/model.int8.onnx`、`tokens.txt` | Sherpa-ONNX SenseVoice Small INT8，`2024-07-17` 中英日韩粤包 |
| `/models/sherpa-onnx/vad/silero_vad.onnx` | Perception 使用的 Silero VAD |
| `/models/thor/depth/yolo26n-depth.engine` | Ultralytics YOLO26n Depth，固定 `1×3×640×640` ONNX 输入 |
| `/models/thor/pose/yolo26s-pose.engine` | Ultralytics YOLO26s Pose，固定 `1×3×640×640` ONNX 输入 |
| `/models/thor/ocr/det.engine`、`rec.engine`、`cls.engine`、`keys.txt` | 检测和识别 ONNX 来自锁定的 RapidOCR 3.9.1 wheel，方向分类使用其中的移动端 Paddle 模型。字符表沿用 Perception 锁定的 PP-OCRv6 字典 |

基础五个文件共 263,627,986 字节，新增五个引擎和一份字符表约 61.2 MB。Docker 本地大小相比初版 A3 的 2.39 GB 增加约 590 MB，增加项包含视觉引擎、系统库和 Python 运行依赖。体积差未按 Docker 层进一步归因。

## 3. 与其他 Perception 版本的差异和原因

对照基线为共同基线 `f05145b` 上的常规 Jetson 构建和早期 A3 镜像 `release.261207.f0a4433-a3-thor-cu128-trt1013`。常规发布保留 `-jetson-jp<版本>` 后缀，由 JetPack 档位选择 L4T 基础镜像。JP5.11 和 JP6.1 的下表细节以各自的 Dockerfile、运行时和模型配置为准。

| 改动 | 常规 Jetson 或早期 A3 | PR #463 的 A3 Thor 实现与原因 |
| --- | --- | --- |
| 独立构建入口 | 常规脚本默认构建 JP5.11，可按 JetPack 档位选择对应 `jetson-base:jp*-torch` | 新增 `--target a3-thor` 和专用 Dockerfile。Thor ADU 使用 DriveOS、Python 3.12、CUDA 12.8 与 TensorRT 10.13，需要单独选择基础系统、二进制依赖和镜像标签 |
| ROS 与音频类型 | 常规 Jetson recipe 使用 Humble 环境构建 `audio_msgs` | A3 宿主挂载 Jazzy，构建时用 `colcon` 生成 Jazzy 版 overlay，并实际导入 `AudioChunk` 类型支持。这样麦克风、ASR、TTS、混音和扬声器沿用同一消息约定 |
| GPU 运行环境 | Jetson 依赖 L4T 镜像与宿主 NVIDIA 驱动注入。通用 Compose 提供 `privileged`、`/dev`、宿主 IPC/PID 和模型目录 | Thor 使用 `runtime: nvidia`、`SYS_NICE` 和显式只读 CUDA/TensorRT 挂载。`SYS_NICE` 用于适配 A3 默认 seccomp 下的 CUDA 初始化。额外挂载 `libnvonnxparser.so.10` 以满足 TensorRT Python binding 的依赖 |
| TensorRT 模型选择 | Jetson 的 VOP、Depth、Pose、OCR 模型包按运行时映射到 JetPack 家族，JP6.1 的参考引擎面向 Orin 与 TRT 10.4 | A3 原生编译并内置引擎。TensorRT 主版本相同仍可能存在 GPU 或次版本兼容差异。`PERCEPTION_TRT_BUNDLE_DIR` 让 Depth、Pose、OCR 直接读取 Thor 包，避免选中 Orin 引擎 |
| VOP 自定义引擎路径 | 公共逻辑会把模型名规范化。自定义路径如果沿用处理后的模型名，可能丢失文件名或目录 | 保留原始 `.engine` 配置，加载同目录的 `vocab.json`。保证 A3 的类别索引与冻结词表匹配，同时保留常规模型名解析路径 |
| OCR 引擎编译 | 典型 Jetson OCR 发布包提供已经按对应 Orin 目标编译的三个 engine | Thor 用检测、识别、分类各自的 TensorRT profile。旧 Paddle 分类 ONNX 将不同轴都命名为 `?`，TensorRT 会把这些轴当成相等的维度。`prepare_ocr_classifier.py` 在解析前固定批量 1、三通道、48×192，完成形状推断和 ONNX 校验，分类器随后在 Thor 上编译成功 |
| 语音推理 | 常规配置默认 TTS 为 TensorRT VITS2，可切换 Matcha、MMS Thai 和 Kokoro。Jetson 还提供匹配各平台的 Sherpa CUDA wheel | A3 使用适配 Python 3.12 ARM64 的 Sherpa CPU 运行时，在 Matcha 基础上增加共享的 MMS Thai 和 Kokoro INT8。可选 VITS2 使用同一模型的 ONNX 和前端资源，构建时校验 Thor 原生引擎后才加入 TTS 选项 |
| Pose 和声音事件 | 通用 Pose 默认 `hybrid`，Jetson 声音事件使用 `tflite_runtime` | A3 Pose 默认 `rules`，同时让卡片 schema 反映当前默认值。声音事件保留 `tflite_runtime` 优先路径，缺少该包时用适配 Python 3.12 ARM64 的 LiteRT |
| 卡片覆盖与元数据 | 早期 A3 主要启用 ASR、VOP。通用配置定义完整的 Perception 插件集合 | 镜像构建时合并通用配置与 A3 覆盖，启用 16 张卡片。注册负载记录完整卡片及类型，条码、音乐和声纹登记为执行卡 |
| DDS 与开机恢复 | 通用服务使用宿主网络、Fast DDS 和 Domain 42 | 在 A3 的 Compose 服务中显式声明 Domain 42 与只读 DDS 配置的环境变量，入口也携带默认值。保留 `restart: always`，让已创建的服务容器随 Docker 开机启动 |

参考构建验证了表中列出的卡片注册和第 7 节所列的模型运行。DepthART、学习型姿态动作及额外手部模型仍需要各自的 Thor 引擎或插件和专项验证。

## 4. ADU 基础设施和连接关系

| 项目 | 运行要求 |
| --- | --- |
| 宿主与容器 | A3 Thor ADU、Docker 和 NVIDIA 容器运行时。服务使用宿主网络和 `SYS_NICE` |
| ROS 2 | `/opt/ros/jazzy` 只读挂载到容器同路径，`RMW_IMPLEMENTATION=rmw_fastrtps_cpp` |
| DDS | 正式服务用 `ROS_DOMAIN_ID=42`，将 `/opt/phanthy-motus/dds-local.xml` 同路径只读挂载并设置 `FASTRTPS_DEFAULT_PROFILES_FILE`，驱动和 Perception 需要一致 |
| CUDA | `/usr/local/cuda-12.8` 同路径只读挂载，将宿主 `libcudart.so.12` 映射为容器 `/opt/thor/lib/libcudart.so` |
| TensorRT | 将宿主 `/usr/lib/aarch64-linux-gnu/` 下的 `libnvinfer.so.10`、`libnvinfer_plugin.so.10`、`libnvonnxparser.so.10` 只读映射到 `/opt/thor/lib/` |
| 服务发现 | MCP 端口 `15720`、ASR WebSocket 端口 `15721`。默认向本机 Agent Core `https://localhost:15678` 注册服务 |
| A3 音视频 | Driver 暴露 D457 RGB `/agibot_a3/camera_chest_front_d457_rgb` 和当前 HAL 麦克风 `/agibot_a3/mic/audio`。ASR 需要单声道 16 kHz S16LE、`format=audio/pcm-16k`、每块至少 1024 字节 |
| 上线运维 | 服务名 `perception`，容器名 `embodied-perception`，本机日志轮转为每个 10 MB、保留 3 个，重启策略为 `always` |

同一台 ADU 上的两个实例会争用同一组宿主端口。隔离验证脚本使用 ROS Domain 143，在进程中直接初始化 Perception，适合单独检查模型和卡片加载。需要画布和真实驱动联调时，应使用正式 DDS 配置，并给待测版本安排独立端口和 Agent Core 配置，或在维护窗口切换现有服务。

## 5. 构建、发布与可复现性

1. 在 A3 Thor 或具备相同运行环境的 Linux ARM64 构建机准备 Docker、ROS Jazzy、`colcon` 和与源码版本对应的模型目录。
2. 使用 Conda 管理 ONNX 导出环境。将权重导出为 ONNX 后，在带 CUDA 12.8 和 TensorRT 10.13 的 Thor 上用 `build_engine.py` 编译。同一份输入的重新编译产物应生成并记录自己的 SHA-256。参考 ADU 的准备目录是 `/agibot/phanthy-perception/a3-full-card-build/models`。
3. 构建脚本校验源码内 `models.sha256` 的五项，并校验构建输入目录 `thor.sha256` 的六项。它校验 Ubuntu Base 和 wheels 下载文件，构建 Jazzy overlay、合并配置、做运行库导入检查，再打包为 ARM64 镜像。APT 使用构建时可用的软件源，若需要逐字节复现，还需固定 APT 软件包和模型编译环境。

### 5.1 准备模型

在仓库根目录准备权重和 ONNX。参考构建用 Ultralytics 8.4.230 将 `yolo26n-depth.pt` 和 `yolo26s-pose.pt` 导出为固定 640×640、batch 1、opset 17 的 ONNX。VOP 用 `export_onnx.py` 导出，参数依次为 `perception` 源码目录和 `yoloe-26s-seg.pt` 路径，输出 ONNX 和配套 `vocab.json`。

OCR 的 `det.onnx`、`rec.onnx` 分别取自 RapidOCR 3.9.1 wheel 中的 `rapidocr/models/PP-OCRv6_det_small.onnx` 和 `rapidocr/models/PP-OCRv6_rec_small.onnx`。方向分类用同一 wheel 的 `rapidocr/models/ch_ppocr_mobile_v2.0_cls_mobile.onnx`，先在 Conda 的 ONNX 环境执行 `prepare_ocr_classifier.py legacy_cls.onnx cls.onnx`。字符表沿用 `model_downloader.py` 中与 PP-OCRv6 匹配的 `keys.txt`。

将模型放到 Thor 上的输入目录。执行下列步骤的 Python 3.12 环境需能导入锁定的 TensorRT bindings，并加载宿主 CUDA 12.8、TensorRT 10.13 和匹配的 `libnvinfer_builder_resource`。编译前可用 `python3 -c 'import tensorrt; print(tensorrt.__version__)'` 验证绑定。以下命令假定 `inputs` 下已有对应 ONNX、VOP 词表和 OCR 字符表。路径可按构建机调整。

```bash
recipe="$PWD/perception/deploy/thor-vop"
inputs=/agibot/phanthy-perception/a3-full-card-build/inputs
models=/agibot/phanthy-perception/a3-full-card-build/models

python3 "$recipe/build_engine.py" "$inputs/yoloe-26s-seg.onnx" "$inputs/vocab.json" "$models/yoloe-26s-seg.engine"
install -D -m 0644 "$inputs/vocab.json" "$models/vocab.json"
python3 "$recipe/build_engine.py" "$inputs/yolo26n-depth.onnx" "$models/thor/depth/yolo26n-depth.engine"
python3 "$recipe/build_engine.py" "$inputs/yolo26s-pose.onnx" "$models/thor/pose/yolo26s-pose.engine"
for role in det rec cls; do
  python3 "$recipe/build_engine.py" "$inputs/$role.onnx" "$models/thor/ocr/$role.engine" --ocr-profile "$role"
done
install -D -m 0644 "$inputs/keys.txt" "$models/thor/ocr/keys.txt"

(
  cd "$models"
  sha256sum thor/depth/yolo26n-depth.engine thor/pose/yolo26s-pose.engine \
    thor/ocr/det.engine thor/ocr/rec.engine thor/ocr/cls.engine thor/ocr/keys.txt \
    > thor.sha256
)
```

按 `models.sha256` 的目录结构放入 SenseVoice 的 `model.int8.onnx`、`tokens.txt` 和 Silero 的 `silero_vad.onnx`。该清单同时固定了 VOP 引擎和词表。自行编译出的 VOP 若与清单的 SHA-256 不一致，构建会拒绝它。需要复现参考提交时应使用对应的已校验 VOP 文件。采用重新编译的 VOP 时，需要先验证引擎和词表，再在对应源码提交中更新清单。

### 5.2 构建镜像

```bash
./deploy/build_perception.sh --target a3-thor \
  --models-dir /agibot/phanthy-perception/a3-full-card-build/models \
  --work-dir /agibot/phanthy-perception/build
```

如果从没有 `.git` 的源码快照构建，设置 `A3_THOR_SOURCE_REVISION` 为该快照对应的完整 Git SHA。需要通过内部 TCR 发版时，使用仓库完整地址作为 `--image`，以具备推送权限的账号添加 `--push`。需要资源中心发现时，在目录支持 `acc_arch=a3-thor` 且提供 `RESOURCE_CENTER_API_KEY` 的环境运行 `--register`。Agent Core 在该平台可配置 `ACC_ARCH=a3-thor`。推送和登记是两个独立环节。

### 5.3 可选构建 VITS2

**准备输入。** 从共用模型的 `e67fccc9fa0c2bd8848dcf93221e18bb3fa4f205` 版本获取 `lc1_male_v6_frontend_146k_jp6_runtime.tar.gz`。包大小为 160,688,390 字节，SHA-256 为 `e3a26c913285ba26d30624be50751fa27c8d6ecb8458ac1ad3b0f0d196794b42`。校验后解压，保留整个 `onnx/`，其中包含三段 FP32 ONNX 和 `onnx_manifest.json`。 [共用 VITS2 v6 模型源](https://www.modelscope.cn/models/lanxijiang/TTSV4_Ch_Eng)

从通用 Perception 的 `vits2-zh-en-male-16k-v6-tensorrt-jp61-trt10.4-orin.tar.gz` 取 `config.json`、`frontend_data/`、`nltk_data/` 和 `tn_cache/`。包大小为 60,568,382 字节，SHA-256 为 `528c31640bd1ff360341559ee550cbd8057cd527b7ba8140a014e9fe20e639ca`。下载地址在 `VITS2_MODEL_ARCHIVES["jp61"]`。该包里的 Orin plans 供 Jetson 使用。 [模型清单](../utils/model_downloader.py)

**在 Thor 上编译。** 使用 CUDA 12.8、TensorRT 10.13 和与宿主版本匹配的 `libnvinfer_builder_resource`。如果在 A3 容器里编译，沿用第 4 节的 GPU 和共享库挂载，并将宿主的 `libnvinfer_builder_resource.so.10.13.1` 只读挂载到 `/opt/thor/lib/` 下。将源码和模型输入挂入容器，输出目录也需在容器内可写。

真机测试在源码临时副本中将 TensorRT `builder_optimization_level` 设为 `0`，三段 FP16 引擎约两分钟编完。下例复用这一参数，源码中的通用编译脚本继续使用级别 `2`。先将 `onnx_release` 和 `frontend_release` 设为含 `onnx/` 和含 `config.json` 的解压目录。

```bash
vits2_models=/agibot/a3-vits2-models
compiler_copy="$(mktemp -d)"
cp -R perception "$compiler_copy/perception"
recipe="$compiler_copy/perception/deploy/thor-vop"
sed -i 's/config.builder_optimization_level = 2/config.builder_optimization_level = 0/' \
  "$recipe/build_engine.py"
python3 "$recipe/build_vits2_models.py" build \
  "$onnx_release" "$frontend_release" "$vits2_models"
python3 "$recipe/build_vits2_models.py" verify "$vits2_models"
```

编译器保留共用模型的 text、flow 和 decoder profile，将三个 plan、设备能力和 TensorRT 版本写入 `engines/a3-thor/`，并生成覆盖整个模型包的 `vits2.sha256`。

**构建镜像。** 回到原始源码目录，把编译输出传给 `--vits2-model-dir`。构建脚本校验模型包、安装锁定的前端依赖，并在画布 TTS 选项中加入 `vits2-zh-en`。Matcha 仍是默认模型。 [VITS2 Python 依赖清单](../deploy/thor-vop/vits2-wheels.lock)

```bash
./deploy/build_perception.sh --target a3-thor \
  --models-dir /agibot/phanthy-perception/a3-full-card-build/models \
  --vits2-model-dir "$vits2_models" \
  --work-dir /agibot/phanthy-perception/build
```

## 6. 部署与回退

在具备上述宿主依赖的 ADU 上，独立部署可把镜像中的 `/deploy/service.yml` 放到 Compose 的 `services:` 下，并用目标标签替换 `__IMAGE__`。参考 ADU 已有 Compose 文件 `/agibot/phanthy-perception/compose.yml`。如需切换该设备，在维护窗口改 `perception.image`，保持宿主挂载和重启策略，再运行以下命令。

```bash
cd /agibot/phanthy-perception
docker compose -p a3-thor-perception up -d --pull never perception
docker inspect embodied-perception \
  --format '{{.Config.Image}} {{.HostConfig.RestartPolicy.Name}} {{.State.Status}}'
docker logs --tail 100 embodied-perception
```

回退时将 Compose 中的镜像标签恢复为切换前记录的标签，再运行同一条命令。参考 ADU 切换前使用的是 `local/perception:release.261207.f0a4433-a3-thor-cu128-trt1013`。默认 Thor Compose 没有把宿主目录挂到整个 `/models`。容器重建前需要处理该目录内已有的业务数据或模型缓存。若要增加持久化，按 TTS 模型、数据库或上传目录分别挂载，以免遮住镜像内置引擎。

## 7. 测试证据与后续验收

| 记录 | 结果 |
| --- | --- |
| 本地回归 | 513 通过、1 跳过、1 排除。被排除的 OCR 线程数量测试在适配前的组合运行中也失败，单独运行通过 |
| ARM64 运行层 | OpenCV ArUco、ZXing、RapidOCR、ONNX Runtime、pyvips 和 LiteRT 导入检查通过 |
| ADU 全量镜像隔离测试 | 初始化 Perception 并枚举到 16 张卡片。Pose 和单目深度实际执行 TensorRT 推理，OCR 读出测试图中的 `123`，Matcha 生成 61,618 字节中文 PCM |
| 早期 A3 实机链路 | `f0a4433` 曾在 A3 上用 D457 RGB 验证 VOP 输出，并验证麦克风 PCM 输入和 ASR 样本转写 |
| 7258f03 实车联调 | 仍需在正式画布下逐项验证实体传感器、扬声器、音乐服务及需要业务数据的卡片。隔离测试中的 TTS 使用预下载宿主模型目录 |
| 90576c7 VITS2 真机测试 | 2026 年 12 月 10 日，A3 ADU 用 TensorRT 10.13.1 构建并加载三个引擎，TTS 卡从 Matcha 切到 `vits2-zh-en` 后生成中文 3.66 秒、英文 3.97 秒、自定义中文 3.28 秒的单声道 16 kHz S16LE WAV |

VITS2 真机测试镜像的 Docker 本地大小为 3,524,209,905 字节，三个 TensorRT plan 共 51,361,436 字节。测试通过独立容器验证了 ADU 端合成，机器人扬声器链路单独验收。

参考 ADU 可运行 `bash /agibot/phanthy-perception/a3-full-card-build/a3-thor-run-smoke.sh` 重跑隔离测试。在其他设备上可按本节的验证项目复查。

### Thor 新增模型清单

以下是参考 ADU 本次构建的 `thor.sha256`，路径相对于模型目录。

```text
2f6d12baea28d9470e1725b01774b9683e7946c64903950f9fc64e9096492b0d  thor/depth/yolo26n-depth.engine
e86c79ff034ce0bc55f08d0766a20313419d3ce75e88a3b696095f2460a9091a  thor/pose/yolo26s-pose.engine
a39c85508f74c960f7a56d2466fa94d9bcf10e0c452f0d20b9e21754a5bf8b8f  thor/ocr/det.engine
cc483b827dd3a9de266c42e20646dd15381d8387f5491eec3e7a441dff7607e7  thor/ocr/rec.engine
427c82ed409176006d393b8f9412843db3de97dd8fdd5d9c299b1392e50e6d76  thor/ocr/cls.engine
b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d  thor/ocr/keys.txt
```

源码入口可从对应提交查阅。 [Thor 构建脚本](../../deploy/build_perception_a3_thor.sh) · [Thor 镜像配方](../deploy/thor-vop/Dockerfile) · [Thor 部署片段](../deploy/thor-vop/service.yml) · [锁定的 Python wheels](../deploy/thor-vop/wheels.lock) · [Jetson 镜像配方](../Dockerfile.jetson) · [早期 PR #463](https://github.com/4paradigm/phanthymotus/pull/463)
