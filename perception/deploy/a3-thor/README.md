# A3 Thor 上的 Perception vop（CPU/ONNX 回退）

这个构建目标只运行 `vop`，用于在 A3 Thor 上验证：

```text
D457 RGB → vop → navi
```

它不依赖 TensorRT 或 Orin 的 engine bundle，在 Perception 的独立 ORT worker 中使用 ONNX Runtime CPU 推理。
`navi` 由 `actucore/deploy/a3-thor` 单独部署。这条路线帧率低，适合先打通
链路，不是最终性能方案。

## 1. 导出 ONNX 模型

在一台有 `ultralytics` 和网络的机器上执行（不必是 A3）：

```sh
python3 perception/tools/export_vop_onnx.py --out ./vop-onnx
```

默认导出 `yoloe-26s-seg.onnx`、`vocab.json` 和 `manifest.json`。CPU 上更轻量的选择：

```sh
python3 perception/tools/export_vop_onnx.py --weights yolov8n.pt --out ./vop-onnx
```

每轮验收使用同一份导出。在构建机或导出机上记录 `manifest.json` 的 SHA256，随验收记录保存。
通过公司文件存储或已授权的 SSH 把三份文件作为一组交付。对照源端记录检查 manifest 的哈希，再放进 A3 的模型目录：

```sh
mkdir -p /opt/phanthy-motus/models/vop
sha256sum vop-onnx/manifest.json
cp vop-onnx/yoloe-26s-seg.onnx vop-onnx/vocab.json vop-onnx/manifest.json /opt/phanthy-motus/models/vop/
```

VOP 加载前按 manifest 检查模型和词表的字节数与 SHA256。模型或词表损坏时会报告具体文件。

如果使用 `yolov8n.onnx`，把 `config.yaml` 里的
`model: /models/vop/yoloe-26s-seg.onnx` 改成对应文件名。

## 2. 构建镜像

在 A3 Thor 或具备 ARM64 构建能力的机器上，从 `phanthymotus` 仓库根目录：

```sh
docker build --platform linux/arm64 \
  -f perception/deploy/a3-thor/Dockerfile \
  -t perception-a3-vop:local .
```

ROS 2 Jazzy 基础镜像不含 ONNX Runtime。额外的 pip 依赖使用 ARM64 Python 3.12 wheel 和 SHA256 锁文件，下载体积约 33 MB。OpenCV 和 NumPy 负责图像解码和预处理，GL/GLib 是发行版 OpenCV 的运行时依赖，WebSockets 支持 Perception 的实时接口，Fast DDS 和 ROS 消息包负责与 A3 通信。实际镜像大小以 ARM64 构建结果为准。

## 3. 启动

镜像把 A3 配置打包到 `/deploy/service.yml`，Motus 部署器从该路径读取服务配置。手动在已装 Motus 的测试机上联调时，先确认没有同名 Perception 容器或端口占用。

```sh
test -s /opt/phanthy-motus/dds-local.xml &&
sed 's|__IMAGE__|perception-a3-vop:local|' perception/deploy/a3-thor/service.yml |
  docker compose -p a3-perception -f - up -d
```

## 4. 验证

先把一张能看清验收目标的照片放到模型目录。在同一个 Perception 容器内，
实际加载模型并跑一帧确认。下面以椅子为例：

```sh
docker exec embodied-perception python3 /work/tools/check_vop_onnx.py \
  --model /models/vop/yoloe-26s-seg.onnx \
  --image /models/vop/chair.jpg --expect chair
```

输出 `ok: true` 表示模型和同批词表可用，并识别出了指定的类别。
若使用 YOLOv8n，命令参数与部署配置都应指向 `yolov8n.onnx`。
在同一个模型目录中保留该模型对应的 `vocab.json`。

再查卡片注册，并打开真实 RGB 流：

```sh
curl -fsS http://127.0.0.1:15720/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
curl -fsS http://127.0.0.1:15720/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"vop","arguments":{"action":"info"}}}'
```

启动 A3 Driver 的 `camera_chest_rgb`，把它的输出接到 vop 输入：

```sh
curl -fsS http://127.0.0.1:15720/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"vop","arguments":{"action":"start","input_topic":"/agibot_a3/camera_chest_front_d457_rgb"}}}'
```

vop 会在 `/agibot_a3/camera_chest_front_d457_rgb/objects` 发布 `data/json`，
把它接到 navi 的检测输入。

## 5. 接到 navi

navi 需要：

- `data/json`：vop 的 `/agibot_a3/camera_chest_front_d457_rgb/objects`
- `image/depth-zlib`：A3 Driver 的 `/agibot_a3/camera_chest_front_d457_depth`
- 下游 `control/velocity`：A3 Driver 的 `loco_servo`

先确认 `loco_servo.info` 里 `dry_run: true`，再调用
`navi.navigate_to`，检查 `preview_velocity`。这一阶段不会让 A3 行走。

## 限制

- A3 配置将 VOP 输入限到 3 fps。真机用静止目标验证时，应检查持续出框的频率和延迟。
- VOP 同时发布像素框和归一化框。Navi 可以用归一化框采样深度。A3 相机仍需现场确认
  RGB 和深度已对齐，并用实际视场和距离核对效果。
- 使用已包含 640×480 深度输出修复的 A3 Driver。Navi 应收到可解码的深度帧，
  在 `navi.info` 中能看到目标框和距离。最后查看 `loco_servo.info` 的速度预览。
