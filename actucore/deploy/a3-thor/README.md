# A3 Thor 上的 ActuCore navi

这个构建目标使用 ROS 2 Jazzy，运行 ActuCore 已有的 `navi`。它使用 CPU，
通过 Motus 本机 ROS 2 域 42 接收 VOP 和深度数据，再输出 `control/velocity`。
A3 Driver 和 Perception 需要分别部署。可参考
[A3 Thor Perception 适配](https://github.com/4paradigm/phanthymotus/pull/463)
确认已有的 VOP 测试环境。

没有可用的 Perception 镜像时，`perception/deploy/a3-thor/` 提供了一条
CPU/ONNX 的验证路线：用 `perception/tools/export_vop_onnx.py` 导出模型，
再用该目录的 Dockerfile 构建 `perception-a3-vop:local`。它不依赖 TensorRT，
帧率较低，适合先打通链路。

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

- A3 胸前 D457 RGB → VOP → `navi` 的物体检测输入。
- 同一 D457 的深度 → `navi` 的 `image/depth-zlib` 输入。A3 Driver 的话题名默认是 `/agibot_a3/camera_chest_front_d457_depth`，在 `navi.info` 检查 `inputs.depth_map` 是否为这条话题。
- `navi` 的 `control/velocity` → A3 的 `loco_servo`。

确认 VOP 能持续出目标框、目标区域有有效深度，且 `loco_servo.info` 显示
`dry_run: true`，然后调用 `navi.navigate_to`，传入 VOP 实际检测到的目标名。
例如画布已启动且能看到 `chair` 时，可以在 A3 上调用：

```sh
curl -fsS http://127.0.0.1:15730/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"navi","arguments":{"action":"navigate_to","target":"chair"}}}'
```

检查 `loco_servo.info.preview_velocity` 是否更新。这一步能验证速度链路。
实动验收使用 A3 Driver 的实动路径，并与 Master 在现场验证走行和停车。

若能直接调用 `navi.info` 但画布上没出现卡片，检查 ActuCore 容器日志里的
`[register] heartbeat`。如果卡片已经出现却不出速度，检查 `navi.info`
的输入绑定、降级提示和最近一次决策。
