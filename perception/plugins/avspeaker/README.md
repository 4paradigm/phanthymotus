# 可见发言人定位与原地转向

Perception 的 avspeaker 根据人声活动和连续唇动选择唯一候选。多人同时动嘴、静音、回放、跟踪歧义或无人时不提供目标。匿名编号只在短时跟踪内有效。单声道无法证明声音来源，画外人说话与画内人同步动嘴仍可能误判。

## 部署和接线

1. 从仓库根目录构建 Perception，使用 perception/Dockerfile.jetson 和构建参数 JP_VERSION=61、ENABLE_AVSPEAKER=1。默认关闭。独立进程使用 /usr/bin/python3 -S 和 /opt/avspeaker，避免覆盖主环境的 NumPy。requirements.avspeaker.txt 的 22 个 CPython 3.10 Linux ARM64 兼容 wheel 在 PyPI 的压缩文件合计 99,884,095 字节。构建时检查 FaceMesh 并打印安装目录大小。实际镜像增量仍需在同一基线分别构建开关两版并比较 docker image inspect 的 Size。
2. 启用 perception/config.yaml 的 plugins.avspeaker.enabled 和 actucore/config.yaml 的 plugins.speaker_facing.enabled。Q1 用 mic.publish_playback_level 开启回放电平。各节点需时钟同步。
3. 将 image/jpeg、audio/pcm-16k 和可选的 motus.playback_level/1 连接到 avspeaker。后者是 std_msgs/String JSON，提供秒级 Unix timestamp 和 rms_s16。视频和音频使用消息头时间。连接 /perception/avspeaker/events 到 speaker_facing。输出为 std_msgs/String JSON，schema 为 motus.visible_speaker/1，包含 timestamp、reference、audio、reason、target，仅 speaking 时包含归一化横坐标 x，左边为 0。
4. 启动数据源及两张处理卡，用 {"action":"follow","seconds":10} 空跑。info 返回 proposed_yaw_rad_s。空跑不发布速度。follow 返回唯一 action_id，执行期间占用 base。到时上报 completed，仅代表时段结束。检查 observed_speaker 判断是否发现过候选。取消、停止、事件异常或掉流超时上报 failed，并附原因。ACP 回执不证明底盘物理停止。
5. 实机还需要支持 motus.control/1 的 base_link 速度执行器，例如 phanthymotus-driver PR #833 的接口。用 control/velocity 连接下游，核验下游的 watchdog 和急停、摄像头方向、通道映射、时延及机器人播放时的抑制效果。仅在现场监督下开放 allow_live，下游须声明 dry_run=false，follow 也须显式传 dry_run=false 和 confirm_hardware=true，并持续提供回放参考。只输出 wz，其他五轴为零。观测过期 250 ms 停止转向，断流 1 秒结束任务。验收时检查取消与断流后的实际停车、ACP 回调和并发底盘动作互斥。

## 回放参考协议

先合入 [Q1 驱动 #917](https://github.com/4paradigm/phanthymotus-driver/pull/917)，默认关闭输出。部署消费端后再启用并连接。示例为 `{"schema":"motus.playback_level/1","timestamp":1797417867.22,"rms_s16":50}`。时间为 Unix 秒，rms_s16 指双通道原始有符号 16 位采样值的均方根，范围 0 至 32768。字段名已约定单位，若额外提供 unit，只接受 s16。

连接参考后，协议错误、过期或不同步的参考不能用于配对。最近 300 ms 内任一有效电平达到 50 时标记回放，不选择发言人。该阈值需在设备上校准。

## 多人连续对话与轨迹路由（可选）

1. 在 `perception/config.yaml` 中将 `plugins.asr.av_dialogue_input` 设为当前 ASR 使用的精确 PCM 输入话题（默认空字符串，关闭）；仅在 `asr_kws_dialogue` 连续对话模式下生效。ASR 会按整段语音采集时间窗口 `[audio_start_ts, audio_end_ts]`（而非转写返回时刻）将 `avspeaker` 事件绑定为 `av_dialogue`（`bound` / `ambiguous` / `overlap` / `unavailable`），并在短暂停顿（≤2 s）期间保留可见人脸几何位置同时清空唇动历史，避免停顿续说丢失轨迹或旧位置误转。
2. 在 Agent Core 中设置环境变量 `AV_DIALOGUE_ASR_TOPIC` 为对应的本地 ASR 输出话题（须以 `/` 开头且以 `/asr` 结尾，默认未设置即关闭）。启用后：
   - 仅在唯一绑定的 `mouth` 语音端点上执行低延迟社交应答（唤醒空喊/“你在听吗”）或“打断一下”播报中断（纯打断短语只请求中断播报，不另开 LLM 轮次）；多端点或非 `mouth` 资源一律退回常规流程，不跨设备广播。
   - 多人同时发言或轨迹歧义（`ambiguous`）只走口头澄清话术，不将混合转写作为工具命令执行。
   - 连续对话忙时去重同时比较 `(text, session_id, speaker/track)`，避免同一会话中不同发言人问同一问题被误判重复而漏答。
   - ActuCore `speaker_facing` 在同会话切换新发言人时要求持续新证据（0.35 s）后再转向，期间保持静止。

## 离线回归

分别在 perception、actucore 和 agent-core 目录运行以下命令，确保对应目录位于 Python 导入路径中。

    python -B -m unittest discover -s tests -p test_avspeaker.py
    python -B -m pytest tests/test_asr_dialogue.py tests/test_asr_dialogue_node.py
    python -B -m unittest discover -s tests -p test_speaker_facing.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_av_dialogue.py tests/test_steer_judge.py
