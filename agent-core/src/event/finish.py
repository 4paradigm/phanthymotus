from typing import Annotated

import log


class Event:
    @log.function_(call=True)
    async def __call__(self):
        """结束当前任务，表示所有步骤已执行完毕"""

        return '完成'


class LocalFinish(Event):
    """A single turn owns its answer. Deferred or cancelled calls cannot publish one."""

    def __init__(self):
        self.answer = ''

    async def __call__(self, answer: Annotated[str, '直接给用户的最终答案，省略来源和处理过程'] = ''):
        """结束本轮。用 finish(answer=...) 将本地问答发送到 /decision_core 文本输出。
        网页问题直接回答，无需渠道转发、建待办或重试。语音按已有播报规则处理。
        无需回答的传感器事件或已完成的动作可调用 finish()。
        """
        result = await super().__call__()
        self.answer = answer.strip() if isinstance(answer, str) else ''
        return result
