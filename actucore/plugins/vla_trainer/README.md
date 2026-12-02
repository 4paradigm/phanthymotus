# 训练管理卡 `vlatrainer`

默认注册，可由管理员以 `plugins.vla_trainer.enabled: false` 关闭。首次添加到画布前，在侧栏齿轮中保存一次配置（可全空）。`start` / `stop` 幂等，只把卡片状态切为 `running` / `idle`；不会连接或启动 Worker、发布 ROS，也不会取消已接纳的上传、编译、训练或部署。`info` 只报告状态、`configured` 和空端口；未配齐时仍可启停、查看目录。`configured: true` 只表示设置齐全，不代表 Worker 已验证凭据。已配置的管理动作仍可在 `idle` 下显式调用。

## 管理配置与信任边界

宿主配置提供默认 Worker **origin**（仅协议、主机和可选端口，无路径、查询或用户信息）；管理 Bearer 优先读取受保护的 YAML `api_key`，为空则读取 `ACTUCORE_VLA_TRAINER_API_KEY`。受信操作者可在侧栏覆盖这两个共享字段；不按画布实例或租户隔离。侧栏保存的值进入 Core 本地配置库；两字段均标为敏感，导出 Solution 时清空，不代表本地加密。不要把管理 Bearer 放进任务参数、提示词或全局 LLM 凭据。**MCP 和画布只允许受信网络及操作者访问**；不向模型展开 `config` 并不等同于鉴权，不能把此管理能力提供给不受信的 MCP 调用方。

`config` 只写当前进程的生效值，不改宿主文件，不请求 Worker。缺省字段保留当前值；显式 `""` 或 `null` 让该字段恢复宿主启动时的默认值。当前画布表单省略留白字段，清空表单并保存不会实时发出显式重置；需要立即重置时可由受信客户端传空值。切换 Worker 前须确认新目的地及凭据的授权；如需换 Bearer，请在同一次保存中更换。已接纳的请求仍使用原先绑定的 endpoint/Bearer。上传、划分、训练和部署的参数逐次传入，不写入共享配置。

跨机推荐 HTTPS：校验证书链及主机名或 IP SAN，私有 CA 可用进程级 `SSL_CERT_FILE`。明文 HTTP 只接受回环（`localhost` 固定到 `127.0.0.1`）及显式 RFC1918 IPv4（`10/8`、`172.16/12`、`192.168/16`）；私网地址不代表传输加密。客户端不读取系统代理、不跟随重定向，也不执行推理或机器人控制。

## 本地 episode 与上传

`list_episodes` 无参数，只读取宿主 `recording_root`；按 ID 升序返回最多 200 个摘要，并给出 `total` 与 `truncated`。真实空目录或缺失目录返回空列表；不读图像或日志内容，不访问 Worker。`ready_for_upload` 仅是轻量预检，最终以完整的上传校验为准。

上传读取 `<plugins.vla_trainer.recording_root>/<episode_id>`（根默认 `/recordings/vla`）。外部生产者须写入已封存的 M1 raw：`manifest.json`、`events.jsonl` 和 `images/<cam_key>/<index>.jpg`（JPEG）或 `.png`；要求 `outcome=success`、`raw_status=valid`，并独立复验原始像素、具名相机、首尾观测和动作序列。不安装或依赖录制卡。`export_status` 不是放行条件。调用只给 ID，例如 MCP `tools/call` 的 `params`：

```json
{"name":"vlatrainer","arguments":{"action":"upload_episode","episode_id":"sim-train-01"}}
```

这会 PUT 到配置 origin 的 `/v1/episodes/sim-train-01`。请求体为定长、分块读取的未压缩 tar；`SHA256SUMS` 校验各原始文件，`X-Content-SHA256` 校验完整包。验证失败不上传；服务器对同 ID、不同内容返回冲突。录制目录外的文件、LeRobot 导出、任意 URL 均不可作为输入。

采集目录始终只读；默认挂载为 `${VLA_RECORDING_DIR:-/opt/embodied/recordings/vla}:/recordings/vla:ro`。打包使用系统 `/tmp` 或管理员指定的安全 `TMPDIR`，不会写入 `recording_root` 或其子目录。显式配置的两条路径各级不得包含符号链接；例如 macOS 上请使用实际路径而不是 `/var` 别名。若 `/tmp` 空间不足，可让服务使用独立可写暂存卷（服务账号所有、建议权限 `0700`），按约两倍 raw 大小留余量；完成打包即释放快照，请求结束后释放 tar。上传时需要 Pillow 做 JPEG/PNG 解码复验（JetPack 6.1 的现有 ActuCore 模型基础镜像已提供；其他镜像需确认 Pillow 可用）。注册、查询或作业管理不导入 Pillow，也不需要 LeRobot 或 Worker 的 Python 模块。

训练流程在**同一张绑定的卡**上显式调用，不会从上传自动训练或部署：

1. 分别 `upload_episode` 上传不同的训练和验证 episode。
2. `create_dataset` 传 `train:["sim-train-01"]`、`val:["sim-val-01"]`、`camera_map:{"top":"base_0_rgb"}`。可明确选 1–3 路子集，另两标准槽为 `left_wrist_0_rgb` 和 `right_wrist_0_rgb`；不会截断第 4 路。
3. 上传/编译可能长于 MCP 调用预算。返回 `state:in_progress` 时保存 `operation_id`，用 `operation_status` 查询；已完成时直接返回 worker 回执（含 `episode_id` 或 `dataset_version`）。本机只允许一个在途上传/编译；回执在内存中保留最近 32 次，不是持久任务队列。重启/超时后确认仍是**同一个 Worker**，再使用相同参数请求。传输和服务器读回各有 600 秒 socket 超时，不是整个任务的截止时间。
4. `submit_job` 传 `request_id`、冻结的 `dataset_version`、同一 `camera_map`、`recipe:"pi05_lora"`、`gpu_ids`、`steps`。只等 worker 受理，不等待训练；使用 `job_status(job_id)` 或 `cancel_job(job_id)` 查询/取消。
5. 仅在需要候选端点时 `deploy_model(request_id,model_version,gpu_ids)`，用 `deployment_status(deployment_id)` / `delete_deployment(deployment_id)` 管理。训练和部署共用全局 `request_id` 空间；每个新任务用新 ID。结果未知时重用**原 request_id、原操作及全部参数**，不同操作/参数返回 409，不能当成功。GPU 忙(409)或暂不可知(503)不会消费 request_id。候选的 `inference_path` 只是元数据；卡不连接它，也不传递管理 token 到推理服务。
