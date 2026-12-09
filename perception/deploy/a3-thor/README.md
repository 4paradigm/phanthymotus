# A3 Thor 上的 Perception vop（CPU/ONNX 回退）

这个构建目标只运行 `vop`，用于在 A3 Thor 上验证：

```text
D457 RGB → vop → navi
```

它不依赖 TensorRT 或 Orin 的 engine bundle，使用 ONNX Runtime CPU 推理。
`navi` 由 `actucore/deploy/a3-thor` 单独部署。这条路线帧率低，适合先打通
链路，不是最终性能方案。

## 1. 导出 ONNX 模型

在一台有 `ultralytics` 和网络的机器上执行（不必是 A3）：

```sh
python3 perception/tools/export_vop_onnx.py --out ./vop-onnx
```

默认导出 `yoloe-26s-seg.onnx` 和 `vocab.json`。CPU 上更轻量的选择：

```sh
python3 perception/tools/export_vop_onnx.py --weights yolov8n.pt --out ./vop-onnx
```

把产物复制到 A3 主机：

```sh
mkdir -p /opt/phanthy-motus/models/vop
cp vop-onnx/yoloe-26s-seg.onnx vop-onnx/vocab.json /opt/phanthy-motus/models/vop/
```

如果使用 `yolov8n.onnx`，把 `config.yaml` 里的
`model: /models/vop/yoloe-26s-seg.onnx` 改成对应文件名。

## 2. 构建镜像

在 A3 Thor 或具备 ARM64 构建能力的机器上，从 `phanthymotus` 仓库根目录：

```sh
docker build --platform linux/arm64 \
  -f perception/deploy/a3-thor/Dockerfile \
  -t perception-a3-vop:local .
```

## 3. 启动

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
