# A3 Thor 上的 ActuCore navi

这个构建目标使用 ROS 2 Jazzy，运行 ActuCore 已有的 `navi`。它使用 CPU，
通过 Motus 本机 ROS 2 域 42 接收 VOP 和深度数据，再输出 `control/velocity`。
A3 Driver 和 Perception 需要分别部署。画布预览使用同一版源码构建的
DRIVE OS 感知镜像，保证 `vop` 和 `visual_depth` 都保留 RGB 源帧时间。
CPU/ONNX 版本只验证检测，不能单独提供此链路需要的深度。

## 准备画布感知镜像

在仓库根目录构建，环境要求见 [DRIVE OS 构建说明](../../../perception/deploy/driveos/README.md)。

```sh
docker build --platform linux/arm64 -f perception/Dockerfile.driveos -t perception-a3-driveos:local .
docker build --platform linux/arm64 -f perception/deploy/a3-thor/Dockerfile.canvas -t perception-a3-canvas:local .
```

预览镜像沿用 DRIVE OS 模型下载及校验流程。专用配置将检测和深度帧率上限分别设为
24 和 16 fps，实际频率及最大间隔仍需测量。仅在独占的预览环境中使用，避免同一端口运行两套感知服务。

## 构建并启动

从 `phanthymotus` 仓库根目录，在 A3 Thor 或有 ARM64 构建能力的机器上构建：

```sh
docker build --platform linux/arm64 -f actucore/deploy/a3-thor/Dockerfile -t actucore-a3-navi:local .
```

镜像内置 `/deploy/service.yml`，可按现有 ActuCore 部署流程使用。
请使用上面的 Dockerfile 单独构建这个测试镜像。通用 ActuCore 的构建脚本仍使用原有 Jetson 目标。
这个 Jazzy 镜像只打包 Navi 和它的控制流模块。Fast DDS 及 ROS 消息包用于连接本机 ROS 2，NumPy 和 OpenCV 用于解码深度和计算目标距离，PyYAML 用于读取服务配置。实际增加的镜像大小以 ARM64 构建结果为准。
在已装 Motus 的 A3 测试机上手动联调时，确认 `/opt/phanthy-motus/dds-local.xml`
存在。以下命令使用标准 ActuCore 容器名和端口，适用于尚未运行 ActuCore 的测试机：

```sh
test -s /opt/phanthy-motus/dds-local.xml &&
sed 's|__IMAGE__|actucore-a3-navi:local|' actucore/deploy/a3-thor/service.yml |
  docker compose -p a3-navi -f - up -d
```

在 A3 测试机上查看卡片清单和状态：

```sh
curl -fsS http://127.0.0.1:15730/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
curl -fsS http://127.0.0.1:15730/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"navi","arguments":{"action":"info"}}}'
```

预期清单含 `navi`，未接线时返回 `state: idle`。在画布上接线：

- 胸前 `camera_chest_front_d457_rgb` 的同一输出分两路给 `vop` 和 `visual_depth`。
- 将 `vop` 的 `/objects` 接到 Navi 的目标检测输入。
- 将 `visual_depth` 的 `/visual_depth` 接到 Navi 的 `image/depth-zlib` 输入。
  两个话题都应以 `/agibot_a3/camera_chest_front_d457_rgb/` 开头。
  未做配准的 `camera_chest_front_d457_depth` 保留独立相机 ID，不能替代这一路。
- `navi` 的 `control/velocity` → A3 的 `loco_servo`。

两路源帧时间必须与 ADU 系统时间可比。检查 VOP 的 `image_stamp` 和深度消息的
`header.stamp`。缺失、未来或过期的输入不能充当新的有效观测。单目深度需要用已知距离现场核对。

确认 VOP 能持续出目标框、目标区域有有效深度，且 `loco_servo.info` 显示
`dry_run: true`，然后调用 `navi.navigate_to`，传入 VOP 实际检测到的目标名。
例如画布已启动且能看到 `chair` 时，可以在 A3 上调用：

```sh
curl -fsS http://127.0.0.1:15730/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"navi","arguments":{"action":"navigate_to","target":"chair"}}}'
```

检查 `loco_servo.info.preview_velocity` 是否更新。这一步能验证速度链路。
此配置只用于静态预览，不能证明实机行走或停车通过。

若能直接调用 `navi.info` 但画布上没出现卡片，检查 ActuCore 容器日志里的
`[register] heartbeat`。如果卡片已经出现却不出速度，检查 `navi.info`
的输入绑定、降级提示和最近一次决策。
