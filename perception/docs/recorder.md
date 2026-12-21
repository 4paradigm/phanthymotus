# recorder 数据录制卡片

`recorder` 是 Perception 中的通用 ROS 2 话题录制卡片。卡片只有一个通配输入端口（`format: "*"`），可以将画布上其他卡片输出的一路或多路 ROS 2 话题（多视角相机、关节状态、深度图、位姿、音频、控制指令、文本，以及 Perception 镜像 ROS 2 环境中已安装的自定义消息接口包）同时连入并按原始频率录制，适用于 VLA 模型训练数据采集、故障回放、传感器标定与离线分析。

## 画布连线与话题识别

1. 将需要录制的上游卡片输出端口拖到 `recorder` 卡片的输入端口（可同时连入多条线，重复连入同一话题自动去重）。
2. 启动项目后，Core 通过既有的 `input_topic` / `input_topics` 与 `camera_info` 将已连接的话题列表传入 `recorder`。
3. `recorder` 根据每个完整 ROS 话题名，从 ROS 2 图中自动发现真实消息类型（如 `sensor_msgs/msg/CompressedImage`、`std_msgs/msg/String`、`sensor_msgs/msg/JointState`、`audio_msgs/msg/AudioChunk` 等）和兼容的 QoS，使用 `raw=True` 订阅原始 CDR 字节流。
4. **消息类型支持边界**：受 ROS 2 Humble `rclpy` 限制，订阅需要加载对应消息类型的 Python 接口包（Perception 镜像已内置全部 ROS 2 标准消息包及 `audio_msgs`）。若连入了镜像中未安装接口包的私有自定义消息类型，该路话题会在 `info` 与归档 `manifest.json` 中标记为 `subscription_status: "unsupported_type"` 并给出可读 `error` 说明，不阻塞同批次其他话题的正常录制。
5. 支持晚到发布者：启动时暂未发布的 topic 会保持 `waiting` 状态并定时重试，发布者上线后自动建立订阅并开始写入。

## 操作接口（Actions）

在项目启动后，可通过画布卡片按钮或 Decision Core / MCP 调用以下动作（同一时刻最多一段进行中的录制）：

| Action | 参数 | 说明 |
|---|---|---|
| `record` | `task`（可选字符串） | 开始录制已连接的所有 ROS 2 话题；`task` 可用于 VLA 训练的任务文本标注或归档备注。 |
| `save` | 无 | 停止当前录制，落盘并打包生成本地 ZIP 归档，返回归档路径（含 `host_path`）与各话题写入统计。 |
| `discard` | 无 | 停止当前录制并清理临时数据，不生成归档。 |

调用 `info` 可随时查看卡片状态、`available_actions`、每路话题的订阅状态与已收消息计数，以及最近一次归档摘要。

## 归档格式与下游读取

每次 `save` 在 `data_dir`（容器内默认 `/models/recorder`，对应宿主机 `/opt/embodied/models/recorder`）原子生成一个无损未压缩 ZIP 归档（`ZIP_STORED`，开启 ZIP64），命名为 `record-YYYYMMDDTHHMMSSZ.zip`。

归档根目录包含三个标准组成部分：

| 文件 | 内容 |
|---|---|
| `manifest.json` | 录制元数据：`episode_id`、`task`、起止时间（Unix 纳秒）、每路原始 ROS 话题名（`topic`）、真实 ROS 类型（`ros_type`）、上游 `camera_info`（如有，可用于多相机视角与内参区分）、接收/写入/丢弃计数及首末时间戳。 |
| `metadata.yaml` | ROS 2 `rosbag2` 标准元信息文件。 |
| `bag_0.db3` | ROS 2 Humble 原生 `sqlite3` 格式 bag，按 topic 保留原始 CDR 字节与录制端接收 Unix 纳秒时间戳（零额外镜像依赖，JetPack 5.1.1 与 6.1 均开箱支持）。 |

### 下游使用方式

解压到目录后即可直接作为标准 ROS 2 bag 使用：

- **ROS 2 CLI**：`ros2 bag info <dir>` 查看摘要，`ros2 bag play <dir>` 回放，`ros2 bag convert` 按需转为 MCAP。
- **ROS 2 Python**：使用 `rosbag2_py.SequentialReader` 按时间戳顺序读取原始消息。
- **无 ROS 环境的训练服务器（VLA / PyTorch / LeRobot）**：
  - 使用纯 Python 库 [`rosbags`](https://gitlab.com/ternaris/rosbags) 直接解析 CDR；或
  - 直接用 Python 标准库 `sqlite3` 读取 `bag_0.db3` 中的 `topics(id, name, type, ...)` 和 `messages(id, topic_id, timestamp, data)` 表，并结合 `manifest.json` 中的 `task`、原始 `topic` 名和 `camera_info` 组织多视角训练样本。
