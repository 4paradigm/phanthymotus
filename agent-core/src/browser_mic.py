"""What the browser microphone says about its own interruptions.

`/ws/mic` carries PCM. When the page had to reopen the microphone, its first
message on the new connection is one short JSON text saying why and for how
long. Printing it here is what makes an outage explainable the next day: the
browser console is gone by then, and from the robot's side an unplugged
microphone, a suspended page and an empty lobby all look like silence.

The endpoint is unauthenticated, so nothing from the message is printed as
received: the reason must be a known code and the numbers are clamped.
"""
import json

# Same codes as agent-core/web/js/mic-watch.js.
REASONS = {
    'socket_closed': '与机器人的连接断开',
    'device_lost': '麦克风被断开',
    'device_muted': '麦克风被系统静音',
    'audio_suspended': '浏览器暂停了收音',
    'capture_stalled': '麦克风停止送出声音',
    'digital_silence': '麦克风送出的一直是完全静音',
}
_MAX_TEXT = 512


def _count(value, limit: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if value != value:  # NaN
        return 0
    return int(max(0, min(value, limit)))


def describe_reopen(text) -> str | None:
    """One log line for a reopen report, or None if it is not a valid one."""
    if not isinstance(text, str) or len(text) > _MAX_TEXT:
        return None
    try:
        report = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(report, dict) or report.get('type') != 'mic_reopened':
        return None
    reason = report.get('reason')
    if not isinstance(reason, str) or reason not in REASONS:
        return None
    down_s = _count(report.get('down_ms'), 7 * 86400 * 1000) / 1000
    attempts = _count(report.get('attempts'), 100000)
    return (f'浏览器麦克风中断后重新打开：{REASONS[reason]}（{reason}），'
            f'中断约 {down_s:.0f} 秒，第 {attempts} 次尝试')
