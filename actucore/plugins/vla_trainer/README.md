# 训练管理卡 `vlatrainer`

默认注册，可由管理员以 `plugins.vla_trainer.enabled: false` 关闭。未配置时 `info` 返回 `configured: false`，不访问网络或磁盘。配置固定的 Worker **origin**（无路径、查询或用户信息）；通过 `ACTUCORE_VLA_TRAINER_API_KEY` 向 ActuCore 进程注入该 Worker 的**管理** Bearer，或在受保护宿主配置中写 `api_key`。不在画布、MCP 参数或全局 LLM 凭据中保存 token。跨机推荐 HTTPS：校验证书链及主机名或 IP SAN，私有 CA 可用进程级 `SSL_CERT_FILE`。明文 HTTP 只接受回环（`localhost` 固定到 `127.0.0.1`）及显式 RFC1918 IPv4（`10/8`、`172.16/12`、`192.168/16`）；私网地址不代表传输加密。客户端不读取系统代理、不跟随重定向。卡不启动 Worker，不执行推理或机器人控制。

上传读取 `<plugins.vla_trainer.recording_root>/<episode_id>`（根默认 `/recordings/vla`）。外部生产者须写入已封存的 M1 raw：`manifest.json`、`events.jsonl` 和 `images/<cam_key>/<index>.jpg`（JPEG）或 `.png`；要求 `outcome=success`、`raw_status=valid`，并独立复验原始像素、具名相机、首尾观测和动作序列。不安装或依赖录制卡。`export_status` 不是放行条件。调用只给 ID，例如 MCP `tools/call` 的 `params`：

```json
{"name":"vlatrainer","arguments":{"action":"upload_episode","episode_id":"sim-train-01"}}
```

这会 PUT 到配置 origin 的 `/v1/episodes/sim-train-01`。请求体为定长、分块读取的未压缩 tar；`SHA256SUMS` 校验各原始文件，`X-Content-SHA256` 校验完整包。验证失败不上传；服务器对同 ID、不同内容返回冲突。录制目录外的文件、LeRobot 导出、任意 URL 均不可作为输入。

采集目录始终只读；默认挂载为 `${VLA_RECORDING_DIR:-/opt/embodied/recordings/vla}:/recordings/vla:ro`。打包使用系统 `/tmp` 或管理员指定的安全 `TMPDIR`，不会写入 `recording_root` 或其子目录。显式配置的两条路径各级不得包含符号链接；例如 macOS 上请使用实际路径而不是 `/var` 别名。若 `/tmp` 空间不足，可让服务使用独立可写暂存卷（服务账号所有、建议权限 `0700`），按约两倍 raw 大小留余量；完成打包即释放快照，请求结束后释放 tar。上传时需要 Pillow 做 JPEG/PNG 解码复验（JetPack 6.1 的现有 ActuCore 模型基础镜像已提供；其他镜像需确认 Pillow 可用）。注册、查询或作业管理不导入 Pillow，也不需要 LeRobot 或 Worker 的 Python 模块。

训练流程在**同一张绑定的卡**上显式调用，不会从上传自动训练或部署：

1. 分别 `upload_episode` 上传不同的训练和验证 episode。
2. `create_dataset` 传 `train:["sim-train-01"]`、`val:["sim-val-01"]`、`camera_map:{"top":"base_0_rgb"}`。可明确选 1–3 路子集，另两标准槽为 `left_wrist_0_rgb` 和 `right_wrist_0_rgb`；不会截断第 4 路。
3. 上传/编译可能长于 MCP 调用预算。返回 `state:in_progress` 时保存 `operation_id`，用 `operation_status` 查询；已完成时直接返回 worker 回执（含 `episode_id` 或 `dataset_version`）。本机只允许一个在途上传/编译；回执在内存中保留最近 32 次，不是持久任务队列。重启/超时后使用**相同参数**再次请求。传输和服务器读回各有 600 秒 socket 超时，不是整个任务的截止时间。
4. `submit_job` 传 `request_id`、冻结的 `dataset_version`、同一 `camera_map`、`recipe:"pi05_lora"`、`gpu_ids`、`steps`。只等 worker 受理，不等待训练；使用 `job_status(job_id)` 或 `cancel_job(job_id)` 查询/取消。
5. 仅在需要候选端点时 `deploy_model(request_id,model_version,gpu_ids)`，用 `deployment_status(deployment_id)` / `delete_deployment(deployment_id)` 管理。训练和部署共用全局 `request_id` 空间；每个新任务用新 ID。结果未知时重用**原 request_id、原操作及全部参数**，不同操作/参数返回 409，不能当成功。GPU 忙(409)或暂不可知(503)不会消费 request_id。候选的 `inference_path` 只是元数据；卡不连接它，也不传递管理 token 到推理服务。
