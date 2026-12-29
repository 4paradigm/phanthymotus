# 范式+ 渠道配置与验收

1. 在范式+目标群创建群机器人，记录群 ID、发送 Webhook 和「接收消息」页面的 EncodingAESKey。
2. 在 Agent Core 打开「设置 → 渠道 → Add Channel → 范式+」。每个群添加一条渠道，填写渠道 ID、机器人账号、群 ID、Webhook URL、回调路径密钥和 EncodingAESKey。回调密钥可沿用原接收卡的值，首次配置可以点击「生成回调密钥」。
3. 点击「复制回调路径」，将路径追加到范式+服务器可访问的网关地址。例如：

   ```text
   https://<回调网关>/api/channel/webhook/fanshi/<渠道ID>/<机器人账号>/<回调密钥>
   ```

   将该路径转发到运行此渠道的 **Agent Core**（默认 HTTPS 端口 15678），保留原路径、查询参数和 POST 请求体。若沿用现有网关，新增这个路径的转发规则；在网关关闭该路径的访问日志，以保护路径密钥。Office 驱动的端口 15750 用于原卡片部署。此 Webhook 路径免 Dashboard HTTP 鉴权，路径密钥就是回调凭据，不能向群聊、工单或第三方公开。
4. 启用渠道，在对应群机器人的「接收消息」页面保存并校验 URL。成功时回调会以纯文本原样回显平台发来的 `echostr`。
5. 在画布把 `channel_request` 和 `channel_reply` 都绑定到刚添加的渠道 ID，接到决策核心并启动智能控制。在群内 @ 该机器人发一条测试文本，确认 `channel_request` 出现消息，回复从 `channel_reply` 投递到同一群。按相同方式添加和绑定其他群。

渠道沿用现有的用户角色授权和会话回复上下文。入站支持群文本，回复支持文本和 PNG/JPEG。回复携带触发消息的 `source_message_id`，保证目标会话正确。旧的收发卡片配置可以按上面的字段重新填写。

同一画布同时接入范式+和飞书时，每个渠道各接一组 `channel_request` 和 `channel_reply`，组内选择相同的渠道 ID。普通回复使用触发消息的 `source_message_id` 自动选择同渠道的回复卡。联调时从两个群分别发送不同的测试编号，确认回复各自回到原群。

飞书主动 @ 受信机器人时只传 `trusted_bot_id`。同一决策核心连接的多个飞书渠道应使用不同的机器人 ID。找不到对应渠道或多个渠道匹配时，系统会拒绝发送。

范式+ 本地监听启动后，直到本群消息被 Agent Core 接收并发布前，渠道显示 `degraded`。地址校验成功、其他群消息或被 ACL 拒绝的消息不代表本群消息已通过验收。新建渠道默认禁用，完成配置后再按步骤启用。

## 协议来源与验收记录

接收协议沿用 Office 接收卡 [PR #921 的回调实现](https://github.com/Lynette0117/phanthymotus-driver/blob/fc2718466b14b40ff148150b5fa00ef73ac4e022/phanthy/office/fanshi_callback.py) 中的 Base64、AES/ECB、PKCS#7 解密与群消息字段校验。发送协议沿用 [PR #634 的发送实现](https://github.com/Lynette0117/phanthymotus-driver/blob/6c4def25daa8e513abe77ec65b3d47d08abdbbf0/phanthy/office/fanshi_message_send.py) 的数值型 `toid` 数组和响应错误码判断。群 ID 在配置与 Agent Core 中按十进制字符串保留，发送时转换为 Python 整数，JSON 序列化精确保留全部数字。暂未取得平台对字符串型 `toid` 的兼容性说明，因此保持已有的数值型协议。为防止平台解析 JSON 数值时发生精度损失，群 ID 必须在 1～9007199254740991（JavaScript 安全整数上限）范围内。新增、修改配置与渠道启动均执行此校验。消息 ID 仍以字符串保留，不受此限制。

2026-12-29 优必选 U1 联调，测试人员确认群内 @ 机器人后画布收到消息，机器人文字回复回到原群。该记录证明单群文本收发链路已在实机打通。原始解密报文及平台响应未留存，最新改动后的多渠道及图片实机回归仍需验收。下例为依据上述实现及回归用例整理的脱敏协议示例，非实机抓包。

```json
{
  "eventtype": "MESSAGE_RECEIVE",
  "groupid": 31,
  "message": {
    "header": {
      "totype": "GROUP",
      "toid": 31,
      "fromuserid": "test-user",
      "messageid": "test-message"
    },
    "body": [
      {"type": "AT"},
      {"type": "TEXT", "content": "你好"}
    ]
  }
}
```

发送示例 `{"message":{"header":{"toid":[31]},"body":[{"type":"TEXT","content":"收到"}]}}`，成功响应示例 `{"errcode":0}`。
