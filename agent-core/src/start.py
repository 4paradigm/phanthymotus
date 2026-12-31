import logsafe
logsafe.install()

import contextlib
import asyncio
import json
import logging
import pathlib
import shutil
import subprocess
import sys
import time

# Fix Python "dual module" bug: start.py runs as __main__, but other modules
# `import start` which creates a SEPARATE module instance with its own globals.
# This ensures `import start` returns the same object as __main__.
sys.modules['start'] = sys.modules[__name__]

import config
import auth
import event
import collector
import scheduler
import daily_summary
import topic_subscriber
import mcp_client
from channel.manager import manager as channel_manager


def _init_resource_files():
    """如果目标 memory 文件不存在，从 defaults 拷贝（冷启动）。"""
    # 镜像内固定路径（不会被 volume mount 遮盖）
    defaults_dir = pathlib.Path('/opt/defaults/memory')
    if not defaults_dir.exists():
        # 本地开发 fallback
        defaults_dir = pathlib.Path('./resource/memory/defaults')

    memory_dir = pathlib.Path('./resource/memory')
    memory_dir.mkdir(parents=True, exist_ok=True)

    if defaults_dir.exists():
        for f in defaults_dir.iterdir():
            if f.is_file():
                target = memory_dir / f.name
                if not target.exists():
                    shutil.copy(f, target)
                    print(f'[startup] copied default: {f.name}')

    # prompt_memory.md 特殊处理：空则从 init 拷贝
    mem = memory_dir / 'prompt_memory.md'
    init = memory_dir / 'prompt_memory_init.md'
    if init.exists() and (not mem.exists() or not mem.read_text().strip()):
        mem.write_text(init.read_text())
        print('[startup] initialized prompt_memory.md from init template')


def _check_dds():
    """Verify that a ROS2/DDS runtime is available on this host.
    Raises RuntimeError with a human-readable message if not."""
    try:
        import rclpy  # noqa: F401
    except ImportError:
        raise RuntimeError(
            '[PhanthyMotus] DDS 服务不可用：未检测到 rclpy。\n'
            'PhanthyMotus 需要安装在具有 ROS2 DDS 服务的系统上。\n'
            '请先安装 ROS2（例如 ros-humble-desktop 或 ros-jazzy-desktop），'
            '并 source /opt/ros/<版本>/setup.bash 后再启动。'
        )

    # Note: do NOT call rclpy.init()/shutdown() here — it corrupts the
    # global rcl context, causing ros2_bridge.start() to fail later.
    # The import check above is sufficient to verify DDS availability.


def _cleanup_stale_mcps():
    pass  # No-op: services self-register via heartbeat


async def _auto_ping_all_mcps():
    """On startup, ping all registered MCPs to populate tools/topics."""
    await asyncio.sleep(5)  # wait for driver containers to be ready
    import api.mcp_manage as mcp_mgr
    for mcp in mcp_mgr._get_mcp_list():
        mcp_id = mcp.get('id', '')
        if not mcp_id:
            continue
        try:
            await mcp_mgr._do_ping(mcp_id)
            print(f'[startup] auto-ping ok: {mcp_id}')
        except Exception as e:
            print(f'[startup] auto-ping failed: {mcp_id}: {e}')


def _register_core_mcp(silent=False):
    """Register agent-core itself as an MCP with decision_core tool."""
    import api.mcp_manage as mcp_mgr

    CORE_MCP_ID = 'agentcore'
    existing = mcp_mgr._get_mcp_list()
    # Remove stale entry if exists, then re-add fresh
    existing = [m for m in existing if m.get('id') != CORE_MCP_ID]

    existing.append({
        'id': CORE_MCP_ID,
        'name': 'AgentCore',
        'transport': 'internal',
        'url': '',
        'render_hint': '',
        'server_name': 'AgentCore',
        'category': 'controller',
        'online': True,
        'tools': [
            {
                'name': 'decision_core',
                'type': 'controller',
                'description': '决策核心 — 订阅多路输入，思考后发布决策到 /decision_core，通过 tool call 执行动作',
                'inputSchema': {'type': 'object', 'properties': {
                    'action': {'type': 'string', 'enum': ['info', 'config'], 'description': 'Action to perform'},
                }},
                'configSchema': {
                    'type': 'object',
                    'properties': {
                        # 云端或本机，二选一。选本机不挑具体模型 —— 用 ModelHub 当前加载的那个，
                        # 换模型在 ModelHub 的模型管理里做。见 modelhub_link.py。
                        # 云端 URL / Key / 模型在选本机时隐藏但照样保存（x-keep-when-hidden），切回来不用重填。
                        # 取值 'cloud' | 'modelhub'。不写 enum：表单渲染器见到 enum 就画成下拉，
                        # 轮不到 format 那条分支
                        'llm_source': {'type': 'string', 'format': 'llm-source', 'default': 'cloud',
                                       'title': '大模型'},
                        'llm_url':   {'type': 'string', 'description': 'LLM API URL',
                                      'x-show-when': {'llm_source': 'cloud'}, 'x-keep-when-hidden': True,
                                      'x-required-when': {'llm_source': 'cloud'}},
                        'llm_key':   {'type': 'string', 'description': 'LLM API Key', 'format': 'password',
                                      'x-show-when': {'llm_source': 'cloud'}, 'x-keep-when-hidden': True,
                                      'x-required-when': {'llm_source': 'cloud'}},
                        'llm_model': {'type': 'string', 'description': 'LLM 模型名称',
                                      'x-show-when': {'llm_source': 'cloud'}, 'x-keep-when-hidden': True},
                        # 搜索和用哪个大模型无关：本机模型也可能要联网拿外部信息，所以两种都显示。
                        # 选 none 时 WebSearch 不进模型的工具表（event.desktop.search_configured）。
                        'search_type': {'type': 'string', 'description': '搜索引擎', 'enum': ['none', 'baidu_search'], 'default': 'none'},
                        'search_base_url': {'type': 'string', 'description': '搜索服务 URL (带 /v1)', 'x-show-when': {'search_type': 'baidu_search'}},
                        'search_api_key': {'type': 'string', 'description': '搜索服务 API Key', 'format': 'password', 'x-show-when': {'search_type': 'baidu_search'}},
                        'trigger_interval_ms': {'type': 'integer', 'description': '采集触发间隔（毫秒）', 'default': 1000},
                        'think_mode': {'type': 'boolean', 'description': '思考模式：开启后模型会先推理再回答，但只给各家支持的最低推理档位（延迟仍高于关闭）；关闭则完全不推理，响应最快', 'default': False},
                        'vision_input': {'type': 'boolean', 'description': '模型支持图片输入（关闭时图片只以文件信息形式给模型，不内联图像内容）', 'default': False},
                        'auto_narration': {'type': 'boolean', 'description': '自动播报：模型长时间不出声时，由系统自动生成一句进展汇报并通过已注册的语音/灯效等输出播报给用户', 'default': True},
                        'narration_silence_seconds': {'type': 'integer', 'description': '主动播报：距上次对用户说话多少秒后自动汇报一次进展（0 = 关闭）', 'default': 15, 'x-show-when': {'auto_narration': 'true'}},
                    },
                    'required': ['llm_url', 'llm_key']
                },
                'topic_in': [
                    {'format': 'data/json'}
                ],
                'topic_out': [
                    {'topic': '/decision_core', 'format': 'data/json'}
                ],
            },
            {
                'name': 'remote_mic',
                'type': 'sensor',
                'description': '浏览器麦克风 — 通过 WebSocket 采集本地麦克风 PCM-16k 音频流',
                'inputSchema': {'type': 'object', 'properties': {}},
                'configSchema': {
                    'type': 'object',
                    'properties': {
                        'device_id': {
                            'type': 'string',
                            'description': '浏览器音频输入设备',
                            'format': 'audio-input-device',
                            'scope': 'instance',
                        },
                    },
                },
                'topic_out': [{'topic': '/remote_control/mic', 'format': 'audio/pcm-16k'}],
            },
            {
                'name': 'remote_message',
                'type': 'sensor',
                'description': '远程文本消息 — 从浏览器发送文本消息到机器人',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'action': {'type': 'string', 'enum': ['send_message'], 'description': 'Action to perform'},
                        'text': {'type': 'string', 'description': '消息文本'},
                    },
                    'required': ['action', 'text'],
                },
                'topic_out': [{'topic': '/remote_control/message', 'format': 'data/json'}],
            },
            {
                'name': 'remote_audio',
                'type': 'sensor',
                'description': '远程音频 — 从浏览器上传音频文件，转换为 PCM-16k 发布到 DDS',
                'inputSchema': {'type': 'object', 'properties': {
                    'action': {'type': 'string', 'enum': ['send_audio'], 'description': 'Action to perform'},
                    'audio_file': {'type': 'string', 'format': 'file', 'accept': 'audio/*', 'description': '音频文件'},
                }, 'required': ['action', 'audio_file']},
                'topic_out': [{'topic': '/remote_control/audio', 'format': 'audio/pcm-16k'}],
            },
            {
                'name': 'remote_image',
                'type': 'sensor',
                'description': '远程图片 — 从浏览器上传图片文件，转换为 JPEG 发布到 DDS',
                'inputSchema': {'type': 'object', 'properties': {
                    'action': {'type': 'string', 'enum': ['send_image'], 'description': 'Action to perform'},
                    'image_file': {'type': 'string', 'format': 'file', 'accept': 'image/*', 'description': '图片文件'},
                }, 'required': ['action', 'image_file']},
                'topic_out': [{'topic': '/remote_control/image', 'format': 'image/jpeg'}],
            },
            {
                'name': 'remote_camera',
                'type': 'sensor',
                'description': (
                    'Remote camera — stream a video device attached to the '
                    'browser as a live image source for the robot. Publishes '
                    'image/jpeg, the same format the on-robot camera drivers '
                    'emit, so any vision card accepts it directly.'
                ),
                'inputSchema': {'type': 'object', 'properties': {
                    'action': {'type': 'string', 'enum': ['start', 'stop', 'info'],
                               'description': 'Action to perform'},
                }, 'required': ['action']},
                'configSchema': {
                    'type': 'object',
                    'properties': {
                        'device_id': {
                            'type': 'string',
                            'description': 'Video input device',
                            'format': 'video-input-device',
                            'scope': 'instance',
                        },
                        'fps': {
                            'type': 'integer', 'minimum': 1, 'maximum': 30,
                            'default': 12, 'scope': 'instance',
                            'description': (
                                'Frames per second. 12 matches the pose card, '
                                'whose action model classifies a clip rather '
                                'than a frame. Capped at 30 because each frame '
                                'is JPEG-encoded on the browser main thread.'),
                        },
                        'width': {
                            'type': 'integer', 'minimum': 160, 'maximum': 1920,
                            'default': 640, 'scope': 'instance',
                            'description': ('Long edge in pixels. Scaled to the '
                                            'camera\'s own aspect ratio, never '
                                            'stretched.'),
                        },
                        # No default, deliberately. See
                        # `remote_camera_declaration`: a guessed focal length
                        # does not break a metric-depth consumer, it makes it
                        # publish wrong metres silently.
                        'camera_fov_deg': {
                            'type': 'number', 'minimum': 1, 'exclusiveMaximum': 180,
                            'scope': 'instance',
                            'title': 'Horizontal field of view (deg)',
                            'description': (
                                '镜头的水平视场角，整个视场不是一半。填了之后这张卡才会'
                                '声明相机内参（motus.camera/1），需要内参的卡片（如 '
                                'visual_depth 的 DepthART 模型）才能用它；留空就什么也'
                                '不声明，那些卡片会拒绝启动并说明原因 —— 这是故意的，'
                                '浏览器不提供焦距，猜一个会让深度静悄悄地错。\n\n'
                                '从设备规格里查（常见 webcam 60–78 度，手机主摄约 '
                                '65–75 度）。这是标称值不是标定：数字变焦、防抖裁切都会'
                                '改变实际视场，所以接上之后用 visual_depth 的 calibrate '
                                '量一次已知距离，把剩下的尺度误差去掉。'),
                        },
                    },
                },
                'topic_out': [{'topic': '/remote_control/camera',
                               'format': 'image/jpeg'}],
            },
            {
                'name': 'payment_cashier',
                'type': 'cashier',
                'multiInstance': True,
                'description': (
                    '通用收银阀门 — 为任意声明了 x-payable 协议的商业设备提供'
                    '统一报价锁价、动态收款码、语音两步改单/取消确认、核验到账后确定性放行履约及安全自动退款。'
                    '下单后请立刻向顾客播报金额与提示扫码并结束本轮，不要等待付款；改单/取消必须等待顾客在下一轮明确确认。'
                ),
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'action': {
                            'type': 'string',
                            'enum': [
                                'order_create',
                                'order_request_modify',
                                'order_request_cancel',
                                'order_confirm_change',
                                'order_abort_change',
                                'order_status',
                            ],
                            'description': 'Order cashier action',
                        },
                        'target_tool': {
                            'type': 'string',
                            'description': '目标付费工具名（留空自动选择唯一绑定的付费卡片）',
                        },
                        'target_action': {
                            'type': 'string',
                            'description': '目标付费动作名（对应目标卡片 x-payable 声明的收费动作）',
                        },
                        'params': {
                            'type': 'object',
                            'description': '传给目标驱动的商品与规格参数对象（严禁包含价格字段）',
                        },
                        'order_id': {
                            'type': 'string',
                            'description': '订单 ID（order_status 留空查询当前活跃订单）',
                        },
                        'new_params': {
                            'type': 'object',
                            'description': '改单或部分取消后的完整新商品参数',
                        },
                        'reason': {
                            'type': 'string',
                            'description': '取消或改单原因',
                        },
                        'confirm_token': {
                            'type': 'string',
                            'description': '上一步 order_request_cancel 或 order_request_modify 返回的确认令牌',
                        },
                    },
                    'required': ['action'],
                    'x-action-params': {
                        'order_create': {
                            'params': ['target_tool', 'target_action', 'params'],
                            'required': ['target_action', 'params'],
                            'description': '创建订单并向大屏推送动态付款码（按后台统一价目表锁价，立刻返回不阻塞）',
                        },
                        'order_request_modify': {
                            'params': ['order_id', 'new_params', 'target_action'],
                            'required': ['order_id', 'new_params'],
                            'description': '第一步：发起待付款订单改单/部分取消提案，遮罩原码并等待顾客下一轮明确确认',
                        },
                        'order_request_cancel': {
                            'params': ['order_id', 'reason'],
                            'required': ['order_id'],
                            'description': '第一步：发起待付款订单取消提案，遮罩原码并等待顾客下一轮明确确认',
                        },
                        'order_confirm_change': {
                            'params': ['order_id', 'confirm_token'],
                            'required': ['order_id', 'confirm_token'],
                            'description': '第二步：顾客在后续新轮次明确回答确认后执行关单（及重出新码）',
                        },
                        'order_abort_change': {
                            'params': ['order_id', 'confirm_token'],
                            'required': ['order_id', 'confirm_token'],
                            'description': '放弃挂起的改单/取消提案，立即揭开大屏遮罩恢复原付款码',
                        },
                        'order_status': {
                            'params': ['order_id'],
                            'required': [],
                            'description': '只读查询指定订单或当前活跃订单状态',
                            'readOnly': True,
                        },
                    },
                },
                'configSchema': {
                    'type': 'object',
                    'properties': {
                        'payment_provider_id': {
                            'type': 'string',
                            'title': '支付通道',
                            'description': '选择该收银阀门绑定的支付通道（请先在 设置 → 支付管理 中添加）',
                            'format': 'payment-provider-select',
                            'scope': 'instance',
                        },
                        'order_timeout_s': {
                            'type': 'integer',
                            'title': '待付款超时（秒）',
                            'minimum': 30,
                            'maximum': 900,
                            'default': 180,
                            'description': '超时未付款自动向支付网关关单并关闭大屏二维码',
                            'scope': 'instance',
                        },
                        'confirm_timeout_s': {
                            'type': 'integer',
                            'title': '语音二次确认超时（秒）',
                            'minimum': 10,
                            'maximum': 120,
                            'default': 30,
                            'description': '改单/取消遮罩等待用户确认的最长时间，超时自动恢复原付款码',
                            'scope': 'instance',
                        },
                        'max_queued_paid_orders': {
                            'type': 'integer',
                            'title': '最大排队已付单数',
                            'minimum': 1,
                            'maximum': 50,
                            'default': 5,
                            'description': '同一设备排队制作中的已付单达到上限时暂停接新单',
                            'scope': 'instance',
                        },
                    },
                    'required': ['payment_provider_id'],
                },
                'topic_out': [{'topic': '/payment/orders', 'format': 'data/json'}],
            }
        ],
        'topic_out': [{'topic': '/decision_core', 'format': 'data/json'}, {'topic': '/payment/orders', 'format': 'data/json'}, {'topic': '/remote_control/mic', 'format': 'audio/pcm-16k'}, {'topic': '/remote_control/message', 'format': 'data/json'}, {'topic': '/remote_control/audio', 'format': 'audio/pcm-16k'}, {'topic': '/remote_control/image', 'format': 'image/jpeg'}, {'topic': '/remote_control/camera', 'format': 'image/jpeg'}],
        'topic_in': [{'format': 'data/json'}],
    })

    # Register Channel as independent internal MCP (no MCP-level topics)
    existing = [m for m in existing if m.get('id') != 'channel']
    existing.append({
        'id': 'channel',
        'name': 'Channel',
        'transport': 'internal',
        'url': '',
        'server_name': 'Channel',
        'category': 'controller',
        'online': True,
        'tools': [
            {
                'name': 'channel_request',
                'type': 'sensor',
                'description': (
                    'Inbound gateway for messaging platforms (Feishu / Telegram / Slack / WeCom / Fanshi+): delivers '
                    'messages users send from a chat app — including image and file attachments — '
                    'into the decision core. You never call this tool. The events it produces carry '
                    'channel="channel:<platform>"; reply to those with channel_reply. '
                    'For a user request about an image, use Read on its path in the event files list '
                    'before describing it. A path alone is not image content; if Read fails or vision '
                    'input is disabled, explain that you cannot see the image.'
                ),
                'inputSchema': {'type': 'object', 'properties': {}},
                'configSchema': {
                    'type': 'object',
                    'properties': {
                        'channel_id': {
                            'type': 'string',
                            'description': 'Select a channel (configure in Settings → Channels first)',
                            'format': 'channel-select',
                            'scope': 'instance',
                        },
                    },
                },
                'multiInstance': True,
                'topic_out': [{'format': 'data/json'}],
            },
            {
                'name': 'channel_reply',
                'type': 'actuator',
                'description': (
                    'Send a reply on a messaging platform (Feishu / Telegram / Slack / WeCom / Fanshi+). '
                    'This is the ONLY way those users receive anything from you — text left in '
                    '`content` reaches nobody. When the triggering event\'s channel attribute starts '
                    'with "channel:" (for example channel="channel:feishu" or '
                    'channel="channel:wecom"), any reply must go through '
                    'this tool, and only to that channel. Whether the event warrants a response at all '
                    'is a separate judgement — see the response rules; when it does not, just finish. '
                    'For Feishu bot collaboration, only set mention_open_id when another bot must '
                    'provide specific information, perform an action, review a result, or receive the '
                    'final result of its request. Never @ for acknowledgements, thanks, repetition, or '
                    'a final message that requires no action. Set expect_reply=true only when the target '
                    'has a concrete unresolved task; it defaults to false. A bot message with '
                    'expect_reply=false must not be followed by another bot @. For a reply, copy '
                    'source_message_id from the exact triggering event. For a proactive request to a '
                    'configured peer, set trusted_bot_id instead. Send text, and/or attach files through '
                    '`files` — paths '
                    'must be under /work or /tmp. Do not use it for on-body channels '
                    '(local_mic / remote_mic / remote_web); answer those with the robot\'s own output tools. '
                    'If the trigger includes a <chat_history channel="..." chat_id="..."> block, that is '
                    'this specific conversation\'s own recent recap — trust it over the shared history for '
                    'what this particular person/chat actually said; other people\'s chats may appear '
                    'elsewhere in your shared history and must not be attributed to this one. '
                    'If the triggering user_role is "viewer" (read-only), you will only be offered '
                    'sensor/resource tools, read-only tools (WebSearch, search_history, memory_recall, '
                    'raw_input_info) plus this one — actuator/processor/delegated tools are rejected; '
                    'reply with what you can read or look up, and say so if the request needs an action '
                    'you cannot take.'
                ),
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'action': {'type': 'string', 'enum': ['send'], 'description': 'Action'},
                        'text': {'type': 'string', 'description': 'Reply text to send to the user'},
                        'mention_open_id': {
                            'type': 'string',
                            'description': (
                                'Optional Feishu bot open_id (ou_...) to @ in the triggering group. '
                                'For a bot-triggered request this must be that sender\'s user_id.'
                            ),
                        },
                        'source_message_id': {
                            'type': 'string',
                            'description': (
                                'Trigger event message_id for an exact reply. Mutually exclusive with '
                                'trusted_bot_id.'
                            ),
                        },
                        'trusted_bot_id': {
                            'type': 'string',
                            'description': (
                                'Configured trusted Bot id for a proactive Feishu group @. Mutually '
                                'exclusive with source_message_id.'
                            ),
                        },
                        'expect_reply': {
                            'type': 'boolean',
                            'default': False,
                            'description': (
                                'Whether the mentioned bot has a concrete unresolved task and should '
                                'reply. Defaults to false for final results.'
                            ),
                        },
                        'files': {
                            'type': 'array',
                            'description': ('Optional files to send. Each item is {"path": "<absolute path inside the container>", '
                                            '"caption": "<optional>"}. Paths must be under /work or /tmp (e.g. camera snapshots '
                                            'or files received earlier at /work/resource/channel_files/...). Images ≤10MB, other files ≤30MB on Feishu.'),
                            'items': {
                                'type': 'object',
                                'properties': {
                                    'path': {'type': 'string', 'description': 'Absolute path of the file to send'},
                                    'caption': {'type': 'string', 'description': 'Optional caption sent with the file'},
                                },
                                'required': ['path'],
                            },
                        },
                    },
                    'required': ['action'],
                },
                'configSchema': {
                    'type': 'object',
                    'properties': {
                        'channel_id': {
                            'type': 'string',
                            'description': 'Select a channel (configure in Settings → Channels first)',
                            'format': 'channel-select',
                            'scope': 'instance',
                        },
                    },
                },
                'multiInstance': True,
            },
        ],
    })

    mcp_mgr._save_mcp_list(existing)
    if not silent:
        print(f'[startup] registered core MCP: {CORE_MCP_ID}')


async def _heartbeat_core_mcp():
    """Periodically re-register agent-core MCP every 30s."""
    import api.mcp_manage as mcp_mgr
    while True:
        await asyncio.sleep(30)
        try:
            _register_core_mcp(silent=True)
        except Exception as e:
            print(f'[heartbeat] core re-register failed: {e}')


async def _auto_start_project():
    """开机自动启动：等待设备就绪后调用统一的 start-project 函数。"""
    import time as _time

    # 等待 MCP 设备 online（最多 30s）
    print('[auto-start] waiting for devices...')
    deadline = _time.time() + 30
    while _time.time() < deadline:
        external = [
            info for mcp_id, info in mcp_client.registry.items()
            if mcp_id not in ('agentcore', 'channel', '__perf__')
        ]
        if external and all(info.get('online') for info in external):
            break
        await asyncio.sleep(2)

    # 调用统一的启动函数
    from api.config import _do_start_project
    await _do_start_project()
    print('[auto-start] done')


@contextlib.asynccontextmanager
async def lifespan(app):
    # 初始化 access token 认证
    auth.init()

    # 初始化资源文件（从 defaults 拷贝缺失文件）
    _init_resource_files()

    # 检查宿主是否有 ROS2 DDS 服务
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _check_dds)

    # 探测宿主架构（用于向 resource-center 过滤镜像目录）。只是预热 memo 并把值写进
    # 日志 —— 「为什么这个组件不显示在驱动市场」全靠这一行排查。
    import hostarch
    print(f'[startup] host facets: acc_arch={hostarch.acc_arch()} cpu_arch={hostarch.cpu_arch()}')

    # 上一次 agent-core 升级留下的 restart helper 容器：等它结束、记下结果、删掉。
    # 后台跑 —— 它这时可能还在对本进程做 compose up，不能等它
    import api.system as _system_api
    loop.run_in_executor(None, _system_api.cleanup_restart_helper)

    # Put the DDS profile in place *before* anything creates a participant —
    # FastDDS reads it once, at first participant creation, so provisioning it
    # after ros2_bridge.start() would have no effect until the next restart.
    # This also self-heals hosts installed before the profile existed, and the
    # bind-mount-created-a-directory case seen on R1.
    import dds_isolation
    _prov = dds_isolation.ensure_profile()
    if _prov:
        print(f'[dds] {_prov}')

    # 上次关机时还在跑的基准测试：那个 asyncio task 已经随进程一起没了，记录却还
    # 标着「进行中」——面板每次打开都会报一次并不存在的跑动。
    try:
        import benchmark_store
        _stale = benchmark_store.mark_stale_runs()
        if _stale:
            print(f'[benchmark] {_stale} 次跑动因重启中断')
    except Exception as _exc:
        print(f'[benchmark] 清理中断跑动失败: {_exc}')

    # 启动 ROS2 bridge（用于 DDS topic 订阅）
    import ros2_bridge
    _ros2_loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, ros2_bridge.start, _ros2_loop)

    # Confirm the isolation actually took effect. A missing or malformed profile
    # makes FastDDS fall back to every interface silently — the robot keeps
    # working and nothing looks wrong until another robot answers a command
    # meant for this one. Checked after the bridge starts so real DDS sockets
    # exist to inspect.
    dds_isolation.check_and_report()

    # Pre-create audio publisher so DDS discovery completes before first use
    _ensure_audio_pub()
    _ensure_mic_pub()

    # 注册 AgentCore 自身为 MCP（含 decision_core 工具）
    await loop.run_in_executor(None, _register_core_mcp)

    # 预先初始化支付放行凭证公钥（仅写入 commerce/public/）并预热价目策略缓存（避免热路径同步读库）。
    # 若精简镜像缺少 cryptography 等依赖，降级告警而非阻断整个机器人启动（收费派单仍 Fail-Closed）。
    try:
        from commerce.gate import warm_cashier_bindings_cache
        from commerce.grant import grant_issuer
        from commerce.store import commerce_store
        _grant_info = await loop.run_in_executor(None, grant_issuer.public_info)
        await loop.run_in_executor(None, commerce_store.warm_policy_cache)
        await loop.run_in_executor(None, warm_cashier_bindings_cache)
        print(f'[startup] commerce payment grant ready (alg={_grant_info.get("alg")})')
    except Exception as _ce:
        print(f'[startup] CRITICAL: commerce payment init degraded ({type(_ce).__name__}: {_ce}); paid dispatch remains fail-closed')

    # 注册 /decision_core 与 /payment/orders output topic 到 inspection
    from api.inspection import register_topic_internal
    await register_topic_internal('/decision_core', 'data/json', 'agentcore')
    await register_topic_internal('/payment/orders', 'data/json', 'agentcore')

    # 启动时 ping 所有已注册 MCP，填充 tools/topics
    asyncio.create_task(_auto_ping_all_mcps())

    # 定期刷新 agent-core 自身注册（30s）
    asyncio.create_task(_heartbeat_core_mcp())

    # 画布编辑锁：闲置 60s 自动释放（惰性检查兜不住被浏览器节流的后台标签页）
    from api import canvas as canvas_api
    canvas_api.start_editor_sweeper()

    # 出网接口偏好。一次 netplan 重新生成就能把另一张网卡的静态默认路由放回来，
    # 而它的 metric 可能更低 —— 于是重启之后机器又没有出口了，表现为每一次 LLM
    # 调用 5 秒超时，而 WiFi 显示已连接、一切正常。在这里重新确立一次。
    #
    # 放在线程里跑：它要和 NetworkManager 做几次 D-Bus 往返，最坏情况下还要等一
    # 次 Reapply，不该挡住启动。没人设置过偏好时它立刻返回。
    try:
        from api.network import ensure_preferred_uplink
        await loop.run_in_executor(None, ensure_preferred_uplink)
    except Exception as _uplink_error:      # noqa: BLE001
        # 网络没理顺不该让机器人起不来，那是更坏的结果。
        print(f'[network] uplink check skipped: {_uplink_error}')

    # 启动 DDS topic 订阅（依据 config event.subscribe_topics）
    topics = config.main.get('event', {}).get('subscribe_topics', [])
    topic_subscriber.start(topics, asyncio.get_event_loop())

    # 订阅 perf_spans topic（用于接收 perception TTS 等异步上报的性能 span）
    from api.inspection import register_topic_internal
    await register_topic_internal('/perception/perf_spans', 'data/json', '__perf__')

    # 启动 collector（信息整理器）
    collector.start()

    # 启动 Channel Manager（消息平台适配器）
    await channel_manager.start()

    # peer discovery
    from peer.registry import registry as peer_registry
    await peer_registry.start()

    # peer state sharing (topic lists over signed HTTPS; DDS is loopback-only)
    from peer import dds_state
    dds_state.start()

    # peer tools, offered to the local LLM as synthetic MCP entries
    from peer import mcp_bridge as peer_mcp_bridge
    peer_mcp_bridge.start()

    async with event.llm:
        # Auto-start project if configured, otherwise reset running state
        if config.main.get('core', {}).get('auto_start', False):
            async def _safe_auto_start():
                try:
                    await _auto_start_project()
                except Exception as e:
                    print(f'[auto-start] ERROR: {e}')
                    import traceback
                    traceback.print_exc()
            asyncio.create_task(_safe_auto_start())
        else:
            # Not auto-starting: clear stale project_running flag from last session
            core = config.main.get('core', {})
            if core.get('project_running'):
                core['project_running'] = False
                config.main['core'] = core

        tasks = [
            asyncio.create_task(event.llm.run_forever()),
            asyncio.create_task(scheduler.run()),
            asyncio.create_task(daily_summary.run()),
        ]
        try:
            from commerce.gate import attach_reconciler_task
            from commerce.reconciler import order_reconciler
            _reconciler_task = asyncio.create_task(order_reconciler.run())
            attach_reconciler_task(_reconciler_task)
            tasks.append(_reconciler_task)
        except Exception as _rec_exc:
            print(f'[commerce] WARNING: order_reconciler startup skipped (degraded mode): {_rec_exc}')
            try:
                from commerce.gate import mark_reconciler_degraded
                mark_reconciler_degraded(f'{type(_rec_exc).__name__}: {_rec_exc}')
            except Exception:
                pass
        try:
            yield
        finally:
            for t in tasks:
                t.cancel()
            await channel_manager.stop()
            from peer.registry import registry as peer_registry
            await peer_registry.stop()
            from peer import dds_state
            dds_state.stop()
            from peer import mcp_bridge as peer_mcp_bridge
            peer_mcp_bridge.stop()
            try:
                await loop.run_in_executor(None, ros2_bridge.stop)
            except (asyncio.CancelledError, RuntimeError):
                ros2_bridge.stop()


# ========== 网络服务 ==========
import fastapi
import fastapi.staticfiles
import uvicorn

app_api = fastapi.FastAPI()

import api.world
app_api.include_router(api.world.router)

import api.file
app_api.include_router(api.file.router)

import api.logging
app_api.include_router(api.logging.router)

import api.config
app_api.include_router(api.config.router)

import api.mcp_manage
app_api.include_router(api.mcp_manage.router)

import api.drivers
app_api.include_router(api.drivers.router)

import api.drivers_v2_endpoint
app_api.include_router(api.drivers_v2_endpoint.router)

import api.deploy_stream
app_api.include_router(api.deploy_stream.router)

import api.registry
app_api.include_router(api.registry.router)

import api.event
app_api.include_router(api.event.router)

import api.system
app_api.include_router(api.system.router)

import api.inspection
app_api.include_router(api.inspection.router)

import api.canvas
app_api.include_router(api.canvas.router)

import api.agent_definition
app_api.include_router(api.agent_definition.router)

import api.skills
app_api.include_router(api.skills.router)

import api.account
app_api.include_router(api.account.router)

import api.solutions
app_api.include_router(api.solutions.router)

import api.history
app_api.include_router(api.history.router)

import api.tasks
app_api.include_router(api.tasks.router)

import api.network
app_api.include_router(api.network.router)

import api.channel
app_api.include_router(api.channel.router)

import api.payment
app_api.include_router(api.payment.router)

import api.peer
# CRITICAL: api.peer.router MUST come after auth_middleware is installed and
# before any catch-all. The /api/peer/inbox/* paths are exempt in auth.py so
# peers can authenticate with Ed25519 signatures instead of ACCESS_TOKEN, but
# that exemption only works if the middleware sees the request first.
app_api.include_router(api.peer.router)

import api.performance
app_api.include_router(api.performance.router)

import api.benchmark
app_api.include_router(api.benchmark.router)

app = fastapi.FastAPI(lifespan=lifespan)
app.middleware('http')(auth.auth_middleware)
app.mount('/api', app_api)

# Auth verify endpoint (exempt from middleware, does its own token check)
@app_api.get('/auth/verify')
async def _auth_verify(request: fastapi.Request):
    if not auth.is_enabled():
        return {'valid': True, 'auth_required': False}
    token = auth._extract_token(request)
    if auth.verify(token):
        return {'valid': True, 'auth_required': True}
    return fastapi.responses.JSONResponse(
        status_code=401,
        content={'valid': False, 'auth_required': True}
    )

import api.motus_stream
app.include_router(api.motus_stream.router)

app.include_router(api.inspection.ws_router)

# ── ACP: 异步动作完成回调接口 ─────────────────────────────────────────────────

@app_api.post('/acp/complete')
async def acp_complete(request: fastapi.Request):
    """Driver 动作完成后回调此接口，通知 Agent Core 解锁 sync() 并注入 steering。"""
    body = await request.json()
    action_id = body.get('action_id')
    status = body.get('status', 'completed')
    result = body.get('result', {})

    if not action_id:
        return {'ok': False, 'error': 'action_id required'}

    # 基准测试的事实记录器要原样的这一份。顺序不重要 —— 记录器自己不依赖它，因为
    # `mark_action_complete` 还有 SSE 那条调用路径根本不经过这个端点。
    import benchmark_facts
    benchmark_facts.note_acp_post(body)

    # **必须在 mark_action_complete 之前问**：一个并发的 barrier 随时可能把这一项
    # 回收掉，回收之后 _pending_silent 里就查不到了，于是一句「播完了」的回执会被
    # 当成新消息唤醒一个 turn。
    silent = mcp_client.completion_is_silent(action_id)

    # 通道1: 解锁 sync() 等待
    mcp_client.mark_action_complete(action_id, body)

    # 通道1.5: 若为商业订单履约回执，交由确定性履约引擎处理（校验 fulfill_nonce + 精准部分退款）
    try:
        from commerce.dispatcher import fulfillment_dispatcher
        await fulfillment_dispatcher.on_acp_complete(action_id, status, result)
    except Exception as _ce:
        print(f'[commerce] on_acp_complete error for {action_id}: {_ce}')

    # 通道2: 进 event_bus → steering 注入 LLM
    import event_bus
    _event = {'type': 'action_complete', 'action_id': action_id,
              'status': status, 'result': result, 'silent': silent}
    await event_bus.enqueue(
        source=f'acp:{action_id}',
        text=json.dumps(_event, ensure_ascii=False),
        payload=dict(_event),
    )

    return {'ok': True, 'action_id': action_id}


# ── System Hooks API ─────────────────────────────────────────────────────────

@app_api.get('/hooks')
async def hooks_list():
    import hooks
    return hooks.list_hooks()


@app_api.post('/hooks/fire')
async def hooks_fire(request: fastapi.Request):
    import hooks
    body = await request.json()
    hook_id = body.get('hook', '')
    params = body.get('params', {})
    if not hook_id:
        return {'error': 'hook field required'}
    results = await hooks.fire(hook_id, extra_params=params)
    return {'ok': True, 'hook': hook_id, 'results': results}


# ── Remote Audio: convert file to PCM-16k and publish to ROS2 ──────────────────
_audio_pub = None

def _ensure_audio_pub():
    """Lazily create the ROS2 publisher for /remote_control/audio."""
    global _audio_pub
    if _audio_pub is not None:
        return _audio_pub
    try:
        from audio_msgs.msg import AudioChunk
        import ros2_bridge
        node = ros2_bridge._node_main
        if node:
            from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
            qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=200,
                             durability=DurabilityPolicy.VOLATILE)
            _audio_pub = node.create_publisher(AudioChunk, "/remote_control/audio", qos)
    except Exception:
        pass
    return _audio_pub

async def publish_audio_file(file_path: str) -> dict:
    """Convert audio file to PCM-16k via ffmpeg and publish chunks to DDS at real-time rate."""
    import subprocess, os, asyncio, time
    pub = _ensure_audio_pub()
    if not pub:
        return {'code': 500, 'message': 'ROS2 not available'}
    if not os.path.isfile(file_path):
        return {'code': 400, 'message': f'文件不存在: {file_path}'}

    proc = subprocess.run(
        ['ffmpeg', '-y', '-i', file_path, '-f', 's16le', '-acodec', 'pcm_s16le',
         '-ar', '16000', '-ac', '1', 'pipe:1'],
        capture_output=True, timeout=30,
    )
    if proc.returncode != 0:
        return {'code': 400, 'message': f'ffmpeg error: {proc.stderr.decode()[:200]}'}

    pcm_data = proc.stdout
    if not pcm_data:
        return {'code': 400, 'message': 'No audio data after conversion'}

    from audio_msgs.msg import AudioChunk
    chunk_size = 1024  # 512 samples @ 16-bit = 32ms per chunk
    batch_size = 4     # send 4 chunks (~128ms) then pace
    silence_chunk = [0] * chunk_size

    # Prepend silence to warm up DDS link (avoid losing initial chunks)
    warmup_chunks = int(0.5 * 16000 * 2 / chunk_size)  # 500ms
    for _ in range(warmup_chunks):
        msg = AudioChunk()
        msg.format = "pcm_16k_16bit_mono"
        msg.data = silence_chunk
        pub.publish(msg)
    await asyncio.sleep(0.3)  # let DDS settle

    offset = 0
    chunks_sent = 0
    start_time = time.monotonic()
    while offset < len(pcm_data):
        chunk = pcm_data[offset:offset + chunk_size]
        offset += chunk_size
        msg = AudioChunk()
        msg.format = "pcm_16k_16bit_mono"
        msg.data = list(chunk)
        pub.publish(msg)
        chunks_sent += 1
        # Pace every batch_size chunks at real-time
        if chunks_sent % batch_size == 0:
            expected_time = chunks_sent * 0.032
            elapsed = time.monotonic() - start_time
            sleep_time = expected_time - elapsed
            if sleep_time > 0.005:
                await asyncio.sleep(sleep_time)

    # Append silence so VAD detects end-of-speech and flushes the utterance
    silence_ms = 800  # must exceed vad_silence_ms (default 400ms)
    silence_bytes = int(16000 * 2 * silence_ms / 1000)  # 16kHz 16-bit mono
    silence_chunk = [0] * chunk_size
    for _ in range(silence_bytes // chunk_size):
        msg = AudioChunk()
        msg.format = "pcm_16k_16bit_mono"
        msg.data = silence_chunk
        pub.publish(msg)
        chunks_sent += 1
    await asyncio.sleep(0.1)

    duration_s = len(pcm_data) / (16000 * 2)
    return {'code': 200, 'data': {'chunks': chunks_sent, 'duration_s': round(duration_s, 2), 'bytes': len(pcm_data)}}

@app_api.post('/remote-audio/upload')
async def _remote_audio_upload(file: fastapi.UploadFile = fastapi.File()):
    """Upload audio file, convert to PCM-16k mono, publish to ROS2 topic."""
    import tempfile, os
    suffix = os.path.splitext(file.filename or '')[1] or '.wav'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
        content = await file.read()
        tmp.write(content)
    try:
        return await publish_audio_file(tmp_path)
    finally:
        os.unlink(tmp_path)

# ── Remote Image: convert file to JPEG and publish to ROS2 ─────────────────────
_image_pub = None

def _ensure_image_pub():
    """Lazily create the ROS2 publisher for /remote_control/image."""
    global _image_pub
    if _image_pub is not None:
        return _image_pub
    try:
        from sensor_msgs.msg import CompressedImage
        import ros2_bridge
        node = ros2_bridge._node_main
        if node:
            from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
            qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=1,
                             durability=DurabilityPolicy.VOLATILE)
            _image_pub = node.create_publisher(CompressedImage, "/remote_control/image", qos)
    except Exception:
        pass
    return _image_pub

async def publish_image_file(file_path: str) -> dict:
    """Re-encode arbitrary uploaded image to JPEG (if needed) and publish once to DDS."""
    import os
    import subprocess
    pub = _ensure_image_pub()
    if not pub:
        return {'code': 500, 'message': 'ROS2 not available'}
    if not os.path.isfile(file_path):
        return {'code': 400, 'message': f'文件不存在: {file_path}'}

    proc = subprocess.run(
        ['ffmpeg', '-y', '-i', file_path, '-frames:v', '1', '-f', 'mjpeg', 'pipe:1'],
        capture_output=True, timeout=30,
    )
    if proc.returncode != 0:
        return {'code': 400, 'message': f'图片解码失败: {proc.stderr.decode(errors="replace")[:200]}'}
    jpeg_bytes = proc.stdout
    if not jpeg_bytes:
        return {'code': 400, 'message': 'No image data after conversion'}

    width = height = 0
    try:
        probe = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=width,height', '-of', 'csv=p=0', file_path],
            capture_output=True, timeout=10,
        )
        if probe.returncode == 0:
            w, h = probe.stdout.decode().strip().split(',')
            width, height = int(w), int(h)
    except Exception:
        pass

    from sensor_msgs.msg import CompressedImage
    msg = CompressedImage()
    msg.format = "jpeg"
    msg.data = list(jpeg_bytes)
    pub.publish(msg)

    return {'code': 200, 'data': {'width': width, 'height': height, 'bytes': len(jpeg_bytes)}}

# ── Mic WebSocket endpoint (receive browser PCM and publish to ROS2) ──────────
_mic_pub = None


def _ensure_mic_pub():
    """Lazily create the ROS2 publisher for /remote_control/mic."""
    global _mic_pub
    if _mic_pub is not None:
        return _mic_pub
    try:
        from audio_msgs.msg import AudioChunk
        import ros2_bridge
        node = ros2_bridge._node_main
        if node:
            from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
            qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=200,
                             durability=DurabilityPolicy.VOLATILE)
            _mic_pub = node.create_publisher(AudioChunk, "/remote_control/mic", qos)
    except Exception:
        pass
    return _mic_pub


_mic_chunk_count = 0
_mic_ws_connected = False


@app.websocket('/ws/mic')
async def _ws_mic(ws: fastapi.WebSocket):
    """Receive PCM-16k audio from browser and publish to ROS2 topic."""
    global _mic_chunk_count, _mic_ws_connected
    await ws.accept()
    _mic_ws_connected = True
    try:
        _ensure_mic_pub()
        while True:
            data = await ws.receive_bytes()
            if _mic_pub:
                from audio_msgs.msg import AudioChunk
                chunk_size = 1024
                offset = 0
                while offset < len(data):
                    chunk = data[offset:offset + chunk_size]
                    offset += chunk_size
                    msg = AudioChunk()
                    msg.format = "pcm_16k_16bit_mono"
                    msg.data = list(chunk)
                    _mic_pub.publish(msg)
                    _mic_chunk_count += 1
    except Exception:
        pass

# ── Camera WebSocket endpoint (receive browser JPEG frames, publish to ROS2) ──
#
# The visual twin of /ws/mic: a video device on whatever machine has the browser
# open becomes an image source for the robot. Published as image/jpeg, the
# format the on-robot camera drivers emit, so no consumer needs a special case.
_camera_pub = None
_camera_frame_count = 0
_camera_ws_connected = False
# Arrival times of the last few frames, for the achieved-rate figure in `info`.
# A configured 12 fps and an achieved 1 fps are indistinguishable from a frame
# counter alone, and the difference decides whether anything temporal can work
# at all: at 1 fps a track expires between frames and the action model never
# accumulates the seconds of history it needs.
_camera_recent: "collections.deque" = __import__("collections").deque(maxlen=30)
# The frame shape the browser actually settled on lives in remote_camera,
# with the code that reads and uses it.
import remote_camera


def _ensure_camera_pub():
    """Lazily create the ROS2 publisher for /remote_control/camera."""
    global _camera_pub
    if _camera_pub is not None:
        return _camera_pub
    try:
        from sensor_msgs.msg import CompressedImage
        import ros2_bridge
        node = ros2_bridge._node_main
        if node:
            from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
            # BEST_EFFORT with a shallow queue, like every other image topic in
            # this project: a late frame is worse than a dropped one, because
            # the action rules measure velocity between frames and a backlog
            # delivered in a burst reads as motion that did not happen.
            qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=2,
                             durability=DurabilityPolicy.VOLATILE)
            _camera_pub = node.create_publisher(
                CompressedImage, "/remote_control/camera", qos)
    except Exception:
        pass
    return _camera_pub


@app.websocket('/ws/camera')
async def _ws_camera(ws: fastapi.WebSocket):
    """Receive JPEG frames from the browser and republish them on DDS."""
    global _camera_frame_count, _camera_ws_connected
    await ws.accept()
    _camera_ws_connected = True
    try:
        _ensure_camera_pub()
        while True:
            data = await ws.receive_bytes()
            if not data or _camera_pub is None:
                continue
            from sensor_msgs.msg import CompressedImage
            msg = CompressedImage()
            try:
                msg.header.stamp = ros2_bridge._node_main.get_clock().now().to_msg()
            except Exception:
                pass
            msg.format = "jpeg"
            msg.data = data
            _camera_pub.publish(msg)
            _camera_frame_count += 1
            # Re-read periodically, not once: the operator can change the card's
            # `width`, and a declaration describing the previous resolution is
            # worse than none — K is in pixels.
            if remote_camera.frame_size() is None or _camera_frame_count % 30 == 0:
                remote_camera.note_frame(data)
            _camera_recent.append(time.time())
    except Exception:
        pass
    finally:
        _camera_ws_connected = False


class _HTTPOnlyStaticFiles(fastapi.staticfiles.StaticFiles):
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return

        async def send_no_cache(message):
            if message['type'] == 'http.response.start':
                headers = dict(message.get('headers', []))
                headers[b'cache-control'] = b'no-cache, no-store, must-revalidate'
                message = {**message, 'headers': list(headers.items())}
            await send(message)

        await super().__call__(scope, receive, send_no_cache)

app.mount('/', _HTTPOnlyStaticFiles(directory='./web', html=True), name='web')


# ========== SSL 自签名证书 ==========
def _ensure_ssl_certs(cert_dir: str = "./resource/certs") -> tuple[str, str]:
    """自动生成自签名 SSL 证书（如不存在）。首次启动生成，后续复用。"""
    cert_path = pathlib.Path(cert_dir) / "cert.pem"
    key_path = pathlib.Path(cert_dir) / "key.pem"
    if cert_path.exists() and key_path.exists():
        return str(cert_path), str(key_path)
    pathlib.Path(cert_dir).mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "openssl", "req", "-x509", "-newkey", "rsa:2048",
        "-keyout", str(key_path), "-out", str(cert_path),
        "-days", "3650", "-nodes",
        "-subj", "/CN=phanthy-motus",
    ], check=True, capture_output=True)
    print(f"[ssl] Generated self-signed certificate: {cert_path}")
    return str(cert_path), str(key_path)


# ========== 启动服务 ==========
if __name__ == '__main__':
    # Suppress noisy "SSL connection is closed" from uvicorn/asyncio
    class _SSLCloseFilter(logging.Filter):
        def filter(self, record):
            return 'SSL connection is closed' not in record.getMessage()

    logging.getLogger('uvicorn.error').addFilter(_SSLCloseFilter())
    logging.getLogger('asyncio').addFilter(_SSLCloseFilter())

    # Drop the dashboard's own polling from the access log.
    #
    # An open dashboard re-asks these four every second or two, and on a robot
    # that has been up for an hour they are half of every line in
    # `docker logs`. That is not a cosmetic complaint: chasing the LLM 400s on
    # Tianyi meant reading around 15209 peer 403s and several hundred of these
    # to find eight lines that mattered.
    #
    # **Only successful polls of known paths are dropped.** Anything 4xx/5xx
    # stays, every other path stays, and every non-access logger is untouched —
    # a filter that hid a failing request would cost more than the noise does.
    _QUIET_POLLS = (
        'GET /api/mcp ',
        'GET /api/topics/status ',
        'GET /api/canvas/edit-status',
        'GET /api/deploying ',
        'GET /api/auth/verify ',
        'POST /api/mcp ',            # driver/perception registration heartbeat
        'POST /api/hooks/fire ',
    )

    # Webhook paths can contain credentials, including on rejected requests.
    _REDACT_PREFIXES = ('/api/channel/webhook/',)

    # How often to report what was suppressed, and from where.
    _SUPPRESSED_REPORT_S = 600.0

    class _AccessPollFilter(logging.Filter):
        """Drop successful polls, but never drop the *fact* that they happened.

        Suppressing them outright would have cost this project a real find: the
        leaked SSE subscription in #234 was spotted only because the driver
        logged every request, and the giveaway was the shape of the volume —
        39k, 53k, 60k, 67k, 74k per hour, climbing. Filter that away and a
        runaway client becomes invisible, which is a worse failure than the
        noise it removes.

        So the lines go and the count stays. Every ten minutes it prints how
        many were suppressed and the three busiest paths; a number that keeps
        growing is the same signal the raw lines carried, at 1/1000th the size.
        """

        def __init__(self):
            super().__init__()
            self._counts: dict[str, int] = {}
            self._last_report = time.monotonic()

        def _maybe_report(self):
            now = time.monotonic()
            if now - self._last_report < _SUPPRESSED_REPORT_S or not self._counts:
                return
            window = now - self._last_report
            self._last_report = now
            total = sum(self._counts.values())
            top = sorted(self._counts.items(), key=lambda kv: -kv[1])[:3]
            self._counts = {}
            detail = ', '.join(f'{p.strip()}×{n}' for p, n in top)
            print(f'[access] suppressed {total} successful polls in '
                  f'{window / 60:.0f} min ({total / window:.1f}/s): {detail}')

        def filter(self, record):
            if isinstance(record.args, tuple) and len(record.args) == 5:
                client, method, path, version, status = record.args
                if isinstance(path, str):
                    for prefix in _REDACT_PREFIXES:
                        if path.startswith(prefix):
                            # Keep webhook access lines visible after redacting
                            # credentials. Callback traffic is operationally
                            # useful, so it intentionally bypasses poll suppression.
                            # Platform/channel are public routing identifiers;
                            # the adapter-owned suffix and query may be secrets.
                            parts = path[len(prefix):].split('?', 1)[0].split('/')
                            public = parts[:2] if len(parts) >= 3 else []
                            safe = all(part and len(part) <= 64 and all(
                                c.isascii() and (c.isalnum() or c in '_.-') for c in part
                            ) for part in public)
                            route = '/'.join(public) + '/' if public and safe else ''
                            record.args = (client, method, prefix + route + '[redacted]', version, status)
                            return True
            msg = record.getMessage()
            if '" 2' not in msg and '" 3' not in msg:
                return True          # not a 2xx/3xx — always keep
            hit = next((p for p in _QUIET_POLLS if p in msg), None)
            if hit is None:
                return True
            self._counts[hit] = self._counts.get(hit, 0) + 1
            self._maybe_report()
            return False

    logging.getLogger('uvicorn.access').addFilter(_AccessPollFilter())

    cert_file, key_file = _ensure_ssl_certs()
    uvicorn.run(app, host='0.0.0.0', port=15678, ws_ping_interval=None,
                ssl_certfile=cert_file, ssl_keyfile=key_file,
                timeout_keep_alive=65)
