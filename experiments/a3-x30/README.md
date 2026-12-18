# AgiBot A3 X30 preview

Source snapshot for [Navi #472](https://github.com/4paradigm/phanthymotus/pull/472) and [Driver #717](https://github.com/4paradigm/phanthymotus-driver/pull/717).
This directory is outside the default runtime. The preview uses dry-run servo feedback only.
No production configuration, deployment credentials or field logs are included.

These files overlay plugins/navi in the pinned preview image. The image supplies the other
plugin dependencies. The canvas uses chest RGB for VOP and visual_depth. The receiver checks
feedback readiness and session continuity. Timing and parking changes are isolated here
so the default navigation card remains unchanged. Native22 is the reference for DeskSession.

## Offline verification

Run `python check_wire.py` in this directory. The test uses synthetic timestamps and a mock publisher.
The two snapshots use the same leg30.py. The wire carries body vx, vy and wz on
`/a3_016_verify/leg30/state/odom`. This historical snapshot assumes `odom → base_link`. Later
A3 016 runs reported `odom → pelvis_link`. Check the actual frames and source
clock before reusing this code. The synthetic check cannot validate either on hardware.

Local X30 regression run included 51 tests and six simulated scenarios covering arrival,
odometry loss, stall, cancellation, foreground obstruction and stationary recheck.
The full operator harness is external to this source snapshot.

Base image ID `sha256:3a0e1160842e634cb5a6ec730c93664fde0e5ea045b9f06623af38dd3f4afc14`
Local session bundle SHA-256 `2ae0afc75446045c2ef0c18c5f45ccae4b99a2cd3cce5dda1165bd74c2c6fa62`


## 2026-12-18 · A3 016 联调留档

本目录保留 X30 源码。下表记录后续独立实验镜像的现场结果，不能据此判定当前 PR 已完成实走验收。

| 场景 | 观察结果 |
| --- | --- |
| 画布静态预览 | 胸前同一 RGB 输出分给 VOP 与 visual_depth，Navi 发送速度，loco_servo 记录预览回执。 |
| X40 三轮短测 | 每轮约 3 秒，分别有 52、52、53 对相邻前进指令。记录内无续包空档，最小余量分别为 20.498、15.098、13.118 ms。静止触发卡死保护，三段不能拼作连续长测。 |
| X40 单独取消测试 | 16 对前进指令无空档。从发出停止请求到收到预览零速回执为 8.775 ms，之后约 1.22 秒未再出现前进指令。该数字不表示机械制动时间。 |

续包余量取前包指令有效期与观测有效期中更早的截止时刻，减去后包在 Driver 完成回调的时刻。序号连续也可能出现负余量。排查时分别对齐源帧、发包、DDS 到达、线程唤醒与回调完成时间。X39 有一次回收与延迟重叠，X40 在短测期间推迟老代自动回收。上述实验改动不随本目录默认部署。

底盘曾使用模拟速度源单独验证迈步。完整验收仍需在同一任务中记录目标、指令、应用回执、实际里程计、取消或到达结果和实测停距。现场持续授权、独立停止与撤权后的真实停稳仍需验证。
