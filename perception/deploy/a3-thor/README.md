# A3 Thor 上的 Perception vop（CPU/ONNX 回退）

这个构建目标只运行 `vop`，用于在 A3 Thor 上验证：

```text
D457 RGB → vop → /objects
```

它不依赖 TensorRT 或 Orin 的 engine bundle，在 Perception 的独立 ORT worker 中使用 ONNX Runtime CPU 推理。
该 CPU 镜像仅验证 VOP 检测。完整静态画布请使用
[DRIVE OS 双卡配置](../../../actucore/deploy/a3-thor/README.md)，该配置单独构建，不改变共享镜像。

## 1. 发布 CPU 验证模型

此步骤只适用于单独的 ONNX 检测验证镜像。发布方使用
`python3 perception/tools/export_vop_onnx.py --out ./vop-onnx` 导出一套
`yoloe-26s-seg.onnx`、`vocab.json` 和 `manifest.json`，在发布记录中固定清单的
字节数和 SHA256，三份文件发布到仓库 `COS_BASE` 下的
`vision/yoloe-26s-seg/onnx/<清单 SHA256>/`。构建者从可信发布记录获得这两个值。
未发布或校验不一致时构建失败。请勿以目标机器上的旧权重替代本次发布。

## 2. 构建镜像

在 A3 Thor 或具备 ARM64 构建能力的机器上，从 `phanthymotus` 仓库根目录：

```sh
docker build --platform linux/arm64 \
  --build-arg VOP_ONNX_MANIFEST_SIZE="${VOP_ONNX_MANIFEST_SIZE:?}" \
  --build-arg VOP_ONNX_MANIFEST_SHA256="${VOP_ONNX_MANIFEST_SHA256:?}" \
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
  --model /opt/a3-vop/yoloe-26s-seg.onnx \
  --image /models/vop/chair.jpg --expect chair
```

输出 `ok: true` 表示模型和同批词表可用，并识别出了指定的类别。
镜像内的模型位于 `/opt/a3-vop`，运行时挂载的 `/models` 不会覆盖它。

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
检查 `image_stamp`、目标框和帧率即可。此处上限为 3 fps，无法评估持续导航。
请勿直连独立的 D457 原生深度流与 RGB 检测结果。两者使用不同的成像坐标系。
