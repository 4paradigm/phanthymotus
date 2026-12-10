# 企业微信智能机器人接入

使用智能机器人 **API 模式长连接**，支持文字、平台语音转写和 JPG/PNG 图片。设备须能访问 `wss://openws.work.weixin.qq.com:443`、`https://work.weixin.qq.com` 及素材主机；无需公网回调 URL、Token 或 EncodingAESKey。

## 接入与验收

1. Dashboard 设置 → 渠道 → Add Channel 选择 **WeCom (企业微信)**，填写唯一 ID。启用 Dashboard 身份验证（`ACCESS_TOKEN` 非空）后可扫码创建机器人并授权，最长等待 5 分钟。接口参考[官方 CLI](https://github.com/WecomTeam/wecom-cli/blob/078e7e10c2c815734892d60b915f155d39e6687b/crates/wecom-cli/src/auth/qrcode.rs)。
2. 扫码失败可手动配置：企业微信工作台 → 智能机器人 → 创建/编辑 → API 配置选择长连接，在 Dashboard 填 **Bot ID、Secret** 并启用。创建权限、可见范围和入群由企业微信管理，凭据保存在本机，不要提交或分享 Secret。
3. 停止智能控制，添加 `channel_request` 和 `channel_reply` 两张卡并选择同一渠道；输入卡的 `data/json` 接 `decision_core`，后者执行器端口接回复卡，配置模型后启动智能控制。`connected` 仅表示订阅认证成功。
4. 默认自动登记新用户为 `viewer`（只读、文字回复）；在渠道用户管理提升为 `operator` 才能读取/发送图片或使用绑定执行器，`owner` 另有用户管理权限，`blocked` 拒收消息。关闭自动审批时需管理员预先登记企微 `user_id`。角色不限制执行器内部动作/参数。
5. 分别测试私聊文字、群聊通过成员选择 **@该机器人**、以及 `operator` 请求发送容器内 JPG/PNG。确认 Activity 有入站和 `channel_reply(files=[{path, caption}])` 调用，企微原会话实际收到文字/图片。识图需支持图片的模型、`vision_input` 和成功执行 `Read`。

## 行为与限制

- Agent 必须用 `channel_reply` 回复，`source_message_id` 使用本轮触发消息 ID；普通模型输出不会发送到企微。复用公共 ChannelManager、Collector、主代理共享历史及按渠道/聊天保存的近期往来，`chat_only`、打断和追加输入沿用公共策略。
- 群聊普通消息由[平台过滤](https://developer.work.weixin.qq.com/document/path/100719)，适配器不按正文猜测 @ 对象；旧配置可选 `bot_name` 仅清理已知名称前缀。同一 Bot ID 只运行一个连接，被接管后停止另一进程再点 Restart；认证期间改凭据会在旧尝试清理后自动接续，停止/删除会阻止接续。
- 文字和图片分别发送；文字及图片说明每条最多 **20,480 UTF-8 字节**，自动按字符边界分段，每段使用独立流 ID 并一次结束。部分失败报告已发送/未发送项目；回执超时提示 `delivery is unknown` 时先检查实际送达情况，避免重发。
- 每条入站/每次回复最多 **10 张、每张 10 MiB**。下载仅限 HTTPS 主机 `ww-aibot-img-1258476243.cos.ap-guangzhou.myqcloud.com`，不跟随跳转，校验格式并用消息 AES 密钥解密；主机变化须核实后更新。日志只分享脱敏原因，不分享媒体 URL、密钥或私密消息。
- 回复窗口 **24 小时**，内存最多保留最近 512 条已接收消息上下文，重启/重连后丢失；`No reply context`/过期时请用户重发并使用新 ID。不支持主动推送、Bot @ Bot、模板卡片、非图片附件或提前占位消息。
- SDK 固定 `wecom-aibot-python-sdk==1.0.2`，Docker 重新解析也保持此版本，其他依赖沿用现有策略。SDK 复用鉴权、心跳、回执、解密，`pyee` 是必需依赖；`yarl`、`cryptography` 等已在主分支中。相对 `ad2b1956`，Python 3.10 分支新增 SDK（64,450 字节）和 `pyee 13.0.1`（40,355 字节），约 **102.3 KiB**：在 Windows 按 Linux ARM64/Python 3.10 安装纯 Python wheel 后统计，含元数据、不含 `.pyc`；未测整镜像层或压缩增量，Python 3.12+ 分支另计。

认证失败检查 API 模式、Bot ID/Secret 和出网；已连接但无输入/回复检查智能控制、接线、角色和消息 ID；图片失败检查格式、大小、素材主机、容器路径白名单和 Read/vision 配置。代码/依赖更新后须重新构建部署镜像；完整 Agent 链路及素材主机仍需部署后实测。

参考：[Bot ID/Secret](https://open.work.weixin.qq.com/help2/pc/21677) · [创建权限](https://open.work.weixin.qq.com/help2/pc/21663) · [长连接协议](https://developer.work.weixin.qq.com/document/path/101463) · [Python SDK](https://github.com/WecomTeam/wecom-aibot-python-sdk)
