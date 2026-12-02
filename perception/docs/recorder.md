# recorder 数据录制卡片

把需要保存的来源接到 Perception 的 `recorder`。所有 JPEG 相机共用一个 `image/jpeg` 输入口，关节观测使用 `sensor/skeleton`。每路一个独立 ROS topic，每条收到的消息按原频率写入。仅接一台相机、仅接单臂的关节、暂时没有消息，都可以录制。迟到的来源从第一条实际消息开始保存。上游设备卡自身启动失败时，Core 会按项目原有规则报告启动失败。采集部分设备时，只将本次使用的设备卡加入画布。

## 连线和视角

在项目停止时编辑连线，启动项目后 Core 通过 `input_bindings` 传入各路 topic 和 Motus 格式，通过按 topic 索引的 `camera_info` 传入可用的厂商相机声明。Core 与 Perception 需一起使用支持该字段的版本。

`plugins.recorder.camera_map` 在 `config.yaml` 中按完整 topic 配置 `camera_id`、`role` 和 `cam_key`，每次仅采用实际连入的条目。默认 TRON2 的头部、左腕、右腕键为 `top`、`wrist_l`、`wrist_r`。其他设备可提供 `motus.camera/1` 的稳定 ID 或配置自己的映射。没有可靠名字的图像仍按原 topic 保存，导出训练集时补充视角标签。互相冲突的身份会报告具体来源。

可在 `expected_frame_ids` 中为已知设备指定 ROS 消息头的预期值。首次装机或换线后，依次遮挡各镜头，核对录制包内的键和实际画面。训练时按键读取图像，勿依赖连线或消息到达顺序。

## 调用和取件

连接 Decision Core 到 recorder 的执行线。项目启动后，一次可以录制一段。画布显示工具声明的三个业务动作，卡片在执行时校验当前状态。

| 状态 | 可调用的动作 | 参数和结果 |
|---|---|---|
| 空闲 | `record` | 可选文本 `task`。返回 UTC 开始时间作为 `episode_id`，例如 `20261202T081530Z`。 |
| 录制中 | `save` | 无参数。结束当前录制，返回 ZIP 路径。 |
| 录制中 | `discard` | 无参数。结束并丢弃当前录制。 |

每段只能成功结束一次。重复开始、空闲时结束，或传入未声明的参数（包括向 `save` 传入 `episode_id`）都会收到 MCP 错误。写脚本时，`save` 和 `discard` 只传 `action`。通用画布可能附带当前端口 topic 和上次填写的任务文本，卡片仅在 `start` 时绑定 topic，仅在 `record` 时保存任务。画布提交文本前会去掉首尾空白，还会将单独的 `true` 或 `false` 转为布尔值，后两者会被 `record` 的文本校验拒绝。需要保留精确文本时通过 MCP 直接传入字符串。通过 `info` 可查看 `available_actions`、当前订阅及各路已收消息。项目关闭时，仍在写入的录制保留为隐藏的 `.partial` 草稿。

默认容器目录为 `/models/recorder`，对应宿主机的 `/opt/embodied/models/recorder`。如调整挂载，同时更新 `data_dir` 与 `host_data_dir`。上例的归档名为 `record-20261202T081530Z.zip`。同一秒内结束并再次开始时，卡片等待下一个可用 UTC 秒开始采集。按 `save` 返回的 `host_path` 通过 SSH 取件即可。归档支持 ZIP64，根目录有三个文件。

| 文件 | 内容 |
|---|---|
| `manifest.json` | 任务原文、录制标识、起止时间、实际连线及身份映射、按话题的写入数、队列丢弃数和消息间隔。零条消息的已连接话题也在清单中。 |
| `metadata.yaml` | rosbag2 写出的存储格式、数据文件、ROS topic 类型和消息数。 |
| `bag_0.mcap` | `sensor_msgs/msg/CompressedImage` 和 `std_msgs/msg/String` 的原始序列化消息。 |

解压到独立目录，执行 `ros2 bag info <解压目录>` 查看汇总；Python 可用 `rosbag2_py.SequentialReader` 按话题读取。bag 时间为录制端在回调入口取得的 Unix 纳秒。消息头和 JPEG 字节保存在原消息中。TRON2 图像的头部时间是驱动中继时间；公开的 joints 消息以 JSON 保存具名关节。录制器使用兼容传感器的 BEST_EFFORT 订阅；队列丢弃计数反映卡片内部可观测的损失。上游或 DDS 的丢帧可能体现在时间间隔中。

需要完整覆盖动作开头时，可先在 `info.topic_in` 中观察本次关注话题的 `received` 与 `last_recv_ns`，确认 DDS 已建立连接后再开始示范。也可以直接录制，事后用各路的 `first_recv_ns` 与全局 `started_at_ns` 比较首样本延迟。全程静默的流会标记 `has_samples: false`。

## 用作训练输入

导出时从 manifest 取任务和视角，从各 topic 取原始时间序列，再按模型的采样频率、容差和窗口组织样本。按关节 `name` 排列位置，保留单臂和不同自由度设备的实际维度。对未连接、零消息或含空 `joints` 的输入使用缺失标记，避免用零值当作真实观测。若训练目标需要执行指令标签，还需与独立的动作来源按时间关联。此卡片的关节输入是实测状态。
