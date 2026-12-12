# 企业微信 Channel 配置与收发验收

本文说明如何创建企业微信智能机器人，并把它接入 Phanthy Motus Agent Core，实现用户与 Agent 收发文字和 JPG/PNG 图片，以及接收平台提供的语音转写文本。Agent Core 使用官方 SDK 的 API 模式长连接接收事件，设备需要能够访问企业微信服务，无需公网域名或 Webhook。

## 1. 创建并配置企业微信机器人

可以先在企业微信中创建机器人，再手动填写凭据；也可以直接使用下一节的扫码方式创建机器人并授权。

手动创建时：

1. 进入企业微信的智能机器人管理界面，创建或编辑一个机器人。
2. 在机器人的 **API 配置** 中选择 **长连接** 模式。
3. 取得该机器人的 **Bot ID** 和 **Secret**，用于 Agent Core 的 Channel 配置。
4. 确认实际测试者可以使用该机器人；需要群聊时，将机器人加入测试群。

创建入口、可见范围和入群权限由企业微信管理，具体要求见[机器人创建权限](https://open.work.weixin.qq.com/help2/pc/21663)和[Bot ID/Secret 说明](https://open.work.weixin.qq.com/help2/pc/21677)。

设备需要能够访问以下服务：

| 地址 | 用途 | 何时需要 |
|------|------|----------|
| `wss://openws.work.weixin.qq.com:443` | 长连接认证、收消息和发送回复 | 始终需要 |
| `https://work.weixin.qq.com` | 创建二维码并查询授权结果 | 扫码接入时需要 |
| `https://ww-aibot-img-1258476243.cos.ap-guangzhou.myqcloud.com` | 下载入站图片 | 接收图片时需要 |

## 2. 在 Agent Core 中添加企业微信 Channel

1. 打开 Agent Core Web Dashboard。
2. 进入 **设置 → 渠道 → + Add Channel**。
3. 选择 **WeCom (企业微信)**，填写唯一且稳定的 **ID**，例如 `hr_wecom`。
4. 选择以下任意一种接入方式。

### 扫码创建并授权

1. 在设备部署配置的 `.env` 中设置非空 `ACCESS_TOKEN`，重启 Agent Core 使 Dashboard 身份验证生效，然后登录 Dashboard。
2. 在添加表单中填好 Channel ID，点击 **企业微信扫码授权**。
3. 用企业微信扫描二维码，按照客户端提示创建机器人并确认授权。一次扫码最长等待 **5 分钟**。
4. 授权完成后，Core 自动保存 Bot ID 和 Secret，并尝试连接。关闭扫码窗口后，在渠道列表检查结果。

连接成功时状态为 `connected`；其他扫码结果按[常见错误](#6-常见错误)处理。过期后可点击 **重新扫码**。

### 手动填写已有机器人凭据

1. 在添加表单中填写：

   - **Platform**：`WeCom (企业微信)`
   - **ID**：例如 `hr_wecom`
   - **Bot ID**：第一节取得的智能机器人 Bot ID
   - **Secret**：同一机器人的长连接 Secret
   - **Enable immediately / Enabled**：开启

2. 点击 **Add**，保存后确认 Channel 状态为 `connected`。
3. 若尚未连接，检查渠道列表中的错误，修正配置或网络后点击 **Restart**。

`connected` 表示长连接订阅认证成功。还需要完成 Canvas 接线并启动智能控制，消息才能进入 Agent。

Secret 只应保存在设备的 Agent Core 配置中，不要写入仓库、文档、截图或聊天记录。Secret 泄露后应在企业微信侧重置，并立即更新 Channel。

## 3. 把 Channel 接入 Decision Core

仅在“设置 → 渠道”中添加 Channel，会建立企业微信连接；还需要在 Canvas 中配置输入与回复两条连接：

1. 停止当前智能控制，进入 Canvas 编辑状态。
2. 添加 `Channel / channel_request` 卡片，在实例配置中选择刚创建的 Channel。
3. 将 `channel_request` 的 `data/json` 输出连接到 `AgentCore / decision_core` 输入。
4. 添加 `Channel / channel_reply` 卡片，在实例配置中选择同一个 Channel。
5. 从 `decision_core` 底部的 **执行器** 端口连接到 `channel_reply` 卡片。
6. 配置模型并启动智能控制，确认两个 Channel 卡片均通过启动自检。

链路如下：

```text
企业微信用户
  → 企业微信长连接事件
  → channel_request
  → decision_core
  → channel_reply
  → 企业微信原会话
```

`channel_reply` 统一通过公共 `ChannelManager`，根据卡片绑定的 Channel 和本轮触发事件的 `source_message_id` 回复原会话。公共路由保留每个 Channel **最近 100 条消息上下文**，消息 ID 不存在或已被淘汰时需用户重发。普通模型输出不会发送到企业微信，必须实际调用 `channel_reply`。

## 4. 群聊与回复能力边界

群聊时先把机器人加入群，再通过成员列表选择 **@当前机器人**。普通群聊消息由企业微信平台过滤。

- 文字与图片分别发送，文字和说明按 **20,480 UTF-8 字节**自动分段。
- 图片仅支持 JPG/PNG，每条入站或每次回复最多 **10 张**，每张最多 **10 MiB**。
- 当前不支持主动推送、Bot @ Bot、模板卡片或非图片附件。

## 5. 五分钟收发验收

1. 在企业微信中找到该智能机器人；找不到时，检查测试者是否位于可使用范围。
2. 向机器人单聊发送：`请只回复：企微链路测试成功`。
3. 在 Agent Core Activity 中确认收到来自 `channel:wecom` 的触发事件。
4. 确认 Decision Core 实际运行，并调用 `channel_reply` 回复当前消息。
5. 确认企业微信客户端原会话收到 `企微链路测试成功`；在测试群中通过成员列表 @机器人重复测试，确认回复出现在原群。

验收通过需要同时满足：Channel 为 `connected`、Activity 有真实入站事件、Decision Core 实际运行、企业微信客户端收到真实回复。容器运行或长连接在线只完成了其中一部分。

### 图片验收

1. 在渠道用户管理中为测试者配置 `operator`；在 `decision_core` 中选用支持图片输入的模型，并开启 `vision_input`。
2. 向机器人发送一张小 JPG/PNG，请求描述图片；确认 Agent 对事件 `files` 中的路径执行 `Read`，再根据实际图像内容作答。
3. 准备一张容器内真实存在的测试图片，例如 `/work/resource/test.png`。请求 Agent 发回当前会话，确认实际调用 `channel_reply(files=[{path, caption}])`，并在客户端收到图片。

只看到附件路径不算识图验收通过。`Read` 失败或 `vision_input` 未开启时，Agent 应说明无法看到图片。出站路径必须是容器路径，并通过公共媒体层的 `/work` 或 `/tmp` 路径白名单。

## 6. 常见错误

| 表现或错误 | 原因 | 处理 |
|------------|------|------|
| 扫码接口 `403` | Dashboard 身份验证未启用 | 配置非空 `ACCESS_TOKEN`，重启 Core 并登录 Dashboard 后重试 |
| 扫码接口 `429` | 进行中的扫码或保留的会话数量达到上限 | 完成或取消不需要的扫码，必要时等待旧会话过期后重试 |
| 扫码 `expired` / `failed` | 等待超过 5 分钟、授权失败或访问企微服务失败 | 重新扫码，检查网络；也可手动填写已有机器人凭据 |
| 扫码 `saved` | 配置已保存，连接未成功 | 在渠道列表查看连接错误，修正后点 **Restart** |
| `duplicate` / `id_conflict` | Bot ID 已配置，或 Channel ID 已被占用 | `duplicate` 时检查已有 Channel；ID 冲突时完成或取消原扫码，或换用其他 ID |
| 认证失败 / 订阅超时 | 凭据不匹配、未使用 API 长连接模式或无法连接企微服务 | 核对 Bot ID、Secret、接入模式及 `openws.work.weixin.qq.com:443` 出网 |
| `Connection taken over` | 其他进程使用同一 Bot ID 建立了连接 | 停止另一设备、脚本或重复 Channel，再点击 **Restart**；被接管后适配器停止自动重连 |
| Channel 已连接但没有消息 | 未配置或启用 `channel_request`，用户被阻止，或群消息没有正确 @机器人 | 检查 Canvas、智能控制、用户角色及群成员列表中的 @对象 |
| Agent 收到消息但没有回复 | 未绑定 `channel_reply`，或模型仅输出普通文本 | 补全执行器连接，确认 Activity 中实际调用了 `channel_reply` |
| `Pending approval` | 自动审批关闭，发送者尚未登记 | 管理员按企微 `user_id` 登记并授予所需角色，再让用户重发 |
| `unknown or expired source_message_id` | 公共路由中没有该消息上下文 | 使用本轮触发事件的消息 ID；旧消息已淘汰时请用户重发 |
| `No reply context` / 回复窗口过期 | 企微回复上下文因重连丢失、被淘汰或超过 24 小时 | 请用户重发，并使用新事件的消息 ID |
| 图片下载或解密失败 | 素材访问失败、图片超限或数据无效 | 检查错误原因、图片格式和大小，以及素材主机出网；请用户重发图片 |
| 识图失败 / 工具受限 | 模型不支持图片、未开启 `vision_input`、`Read` 失败或用户角色受限 | 对照图片验收步骤检查模型、工具、角色和容器内图片路径 |
| 出站图片被拒绝 | 路径未通过白名单、文件不存在、非 JPG/PNG 或超限 | 使用容器内有效图片，控制数量和大小，并检查公共媒体层错误 |
| 部分发送失败 | 文字分段或图片中有一部分成功，后续项目失败 | 按错误中的已发送/未发送项目处理，只重试未成功部分 |
| `delivery is unknown` | 等待 ACK 超时或发送被取消，无法确定平台是否已收取 | 先检查客户端实际送达情况，再决定是否重发 |

## 7. 最小安全边界

- Bot ID 对应的 Secret、Dashboard 访问令牌、图片签名 URL 和 AES 密钥不写入 Git、截图或共享日志。
- 机器人可使用范围和所在群只包含实际使用者；扩大范围前确认用户角色和绑定工具的能力。
- 用户角色沿用公共 Channel ACL，新用户默认是 `viewer`；需要执行绑定工具时由管理员授予相应权限，关闭自动审批时先登记企微 `user_id`。
- `channel_reply` 是 Agent 向企业微信发送回复的统一出口，只回复当前消息对应的会话。
- 同一 Bot ID 只保持一个有效连接。

## 官方参考

- [智能机器人 Bot ID/Secret](https://open.work.weixin.qq.com/help2/pc/21677)
- [智能机器人创建权限](https://open.work.weixin.qq.com/help2/pc/21663)
- [智能机器人群聊与接收消息说明](https://developer.work.weixin.qq.com/document/path/100719)
- [智能机器人长连接协议](https://developer.work.weixin.qq.com/document/path/101463)
