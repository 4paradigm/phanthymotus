"""
test_llm_error_in_200_body.py — HTTP 200 包着的错误必须报成错误，不能变成一条空回复。

真实故障（2026-12，Orin 上的 agent-core）：LLM 地址填成
https://agent-api.bigmodel.cn/api/agent/managed，那里没有 /chat/completions，网关却回

    HTTP 200  Content-Type: application/json
    {"code":500,"msg":"404 NOT_FOUND","success":false}

openai SDK 对 200 不抛错；流式路径的 SSE 解码器在这段 JSON 里找不到 `data:` 行，于是
0 个 chunk，拼出 content='' 的「回复」。容器日志里是
`glm ok 0.31s | usage=N/A | stream chunks=0`，画布 0 tokens，没有工具调用，也没有一行
报错 —— 配错了只会悄悄不响应；设置页的「测试」走非流式，resp.model 是 None 照样
显示「成功」。

这里锁四件事：
  1. 流式：JSON 错误体 → LLMResponseError，信息里有地址和响应体，归类 bad_response，
     不重试；
  2. 流式：正常结束却一帧回复都没有（0 帧，或帧里全是错误对象）→ 同样报错；
     不支持流式、一次性回完整 chat.completion 的网关则照常可用；
  3. 非流式：choices 为空 / 回了一段非 JSON 文本 → 同样报错，而不是
     'NoneType' object is not subscriptable；
  4. 设置页 /api/config/test 对这种 200 显示失败，并带上响应体。

Run: cd agent-core && python3 -m pytest tests/test_llm_error_in_200_body.py
"""
import asyncio
import importlib
import json
import os
import pathlib
import sys
import tempfile
import types

import httpx
import pytest
from openai.types.chat import ChatCompletion

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

# `client/__init__.py` 里的 `llm = client.llm.Client()` 把同名子模块属性盖掉了，
# 只能走 sys.modules 拿到真模块（和 test_llm_streaming.py 同样的绕法）。
import client.llm  # noqa: E402,F401
llm_mod = importlib.import_module('client.llm')

URL = 'https://fake/v1'
ERROR_BODY = '{"code":500,"msg":"404 NOT_FOUND","success":false}'


# ── 假的 endpoint ─────────────────────────────────────────────────────────────

def _http_response(body: str, content_type: str) -> httpx.Response:
    """SDK 流对象底下那个 httpx.Response：状态 200，内容和类型由用例决定。"""
    return httpx.Response(200, headers={'content-type': content_type}, content=body.encode(),
                          request=httpx.Request('POST', URL + '/chat/completions'))


class _Stream:
    """openai.AsyncStream 的形状：可迭代、有 close()、有 .response。"""

    def __init__(self, chunks=(), response=None):
        self._chunks = list(chunks)
        self.response = response
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)

    async def close(self):
        self.closed = True


class _Endpoint:
    """create() 原样返回 result：流式给 _Stream，非流式给 SDK 会给的那种对象。"""
    base_url = URL

    def __init__(self, result):
        self.result = result
        self.calls = []
        outer = self

        class _Completions:
            async def create(self, **kwargs):
                outer.calls.append(kwargs)
                return outer.result

        self.chat = type('C', (), {'completions': _Completions()})()


def _client(endpoint):
    """绕过 _init_clients，只装一个假 endpoint。"""
    c = llm_mod.Client.__new__(llm_mod.Client)
    c.client_list = [endpoint]
    c.config_list = [{'url': URL, 'key': 'sk-x', 'model': 'glm', 'think_mode': False}]
    c._endpoint_dead = [False]
    return c


def _call(endpoint):
    return asyncio.run(_client(endpoint)(
        message_list=[{'role': 'user', 'content': '把 z 设为 0.4'}], tool_list=[]))


@pytest.fixture(autouse=True)
def _stream_on():
    saved = llm_mod.STREAM_ENABLED
    llm_mod.STREAM_ENABLED = True
    yield
    llm_mod.STREAM_ENABLED = saved


# ── 1. 流式：200 包着的 JSON 错误体 ───────────────────────────────────────────

def test_stream_json_error_body_is_an_error():
    """修之前：0 chunk → content='' 的「回复」，日志一句 ok，画布什么都没有。"""
    stream = _Stream(response=_http_response(ERROR_BODY, 'application/json'))
    ep = _Endpoint(stream)
    with pytest.raises(llm_mod.LLMResponseError) as exc:
        _call(ep)
    msg = str(exc.value)
    # 说得清哪个地址、回了什么、该查什么
    assert 'HTTP 200' in msg
    assert '404 NOT_FOUND' in msg
    assert URL in msg and 'glm' in msg
    assert '接口地址' in msg
    assert exc.value.body == ERROR_BODY
    assert exc.value.status_code == 200
    # 配错了重发只会再拿一次同样的 200：归类 bad_response，不重试
    assert llm_mod._classify_error(exc.value) == (llm_mod.LLMErrorKind.BAD_RESPONSE, None)
    assert len(ep.calls) == 1
    assert stream.closed


def test_stream_json_completion_is_accepted():
    """不支持流式、把完整 chat.completion 一次性回来的网关不该被当成错误。"""
    body = json.dumps({
        'choices': [{'message': {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'c1', 'type': 'function',
             'function': {'name': 'motion_planner', 'arguments': '{"z":0.4}'}}]}}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15},
    })
    msg = _call(_Endpoint(_Stream(response=_http_response(body, 'application/json; charset=utf-8'))))
    assert msg['content'] == ''
    assert msg['tool_calls'][0]['function']['name'] == 'motion_planner'
    assert msg['_usage']['prompt_tokens'] == 10


def test_stream_json_context_overflow_still_classifies_as_overflow():
    """有的网关把 context length 的报错也包在 200 里，那种要走压缩重试那条路。"""
    body = '{"error":{"message":"This model\'s maximum context length is 8192 tokens"}}'
    with pytest.raises(llm_mod.LLMResponseError) as exc:
        _call(_Endpoint(_Stream(response=_http_response(body, 'application/json'))))
    assert llm_mod._classify_error(exc.value)[0] == llm_mod.LLMErrorKind.CONTEXT_OVERFLOW


def test_body_snippet_is_bounded():
    """一页 HTML 不该整个进画布的 error 事件。"""
    body = '{"error":"' + 'x' * 5000 + '"}'
    with pytest.raises(llm_mod.LLMResponseError) as exc:
        _call(_Endpoint(_Stream(response=_http_response(body, 'application/json'))))
    assert len(exc.value.body) <= llm_mod.BODY_SNIPPET_CHARS + 1


# ── 2. 流式：正常结束却没有回复 ──────────────────────────────────────────────

def test_stream_with_no_chunks_is_an_error():
    """text/html 之类的 200 页面：SSE 解码器一帧都解不出来。"""
    with pytest.raises(llm_mod.LLMResponseError) as exc:
        _call(_Endpoint(_Stream(response=_http_response('<html>login</html>', 'text/html'))))
    assert 'text/html' in str(exc.value)
    assert '没有任何数据帧' in str(exc.value)


def test_stream_of_error_frames_is_an_error():
    """SSE 里塞的是 {"code":500,...} 这类错误对象：有帧，但没有一帧是回复。"""
    frames = [{'code': 500, 'msg': '404 NOT_FOUND', 'success': False}]
    with pytest.raises(llm_mod.LLMResponseError) as exc:
        _call(_Endpoint(_Stream(frames, response=_http_response('', 'text/event-stream'))))
    assert '404 NOT_FOUND' in str(exc.value)


def test_usage_only_tail_frame_is_not_mistaken_for_no_answer():
    """include_usage 的最后一帧没有 choices —— 只要前面有回复帧就是正常的。"""
    frames = [
        {'choices': [{'delta': {'content': '好'}, 'finish_reason': 'stop'}]},
        {'choices': [], 'usage': {'prompt_tokens': 3, 'completion_tokens': 1, 'total_tokens': 4}},
    ]
    msg = _call(_Endpoint(_Stream(frames, response=_http_response('', 'text/event-stream'))))
    assert msg['content'] == '好'
    assert msg['_usage']['total_tokens'] == 4


class _SpyBody(httpx.AsyncByteStream):
    """记录有没有人来读响应体。"""

    def __init__(self):
        self.read = False

    async def __aiter__(self):
        self.read = True
        yield b'data: ...'


def test_sse_mislabeled_as_text_plain_is_not_preread():
    """把 SSE 标成 text/plain 的网关是有的：不预读，照常按流式走。

    预读会让首 token 看门狗对这种网关失效（aread() 要等整段流到齐）。
    """
    frames = [{'choices': [{'delta': {'content': 'hi'}, 'finish_reason': 'stop'}]}]
    body = _SpyBody()
    response = httpx.Response(200, headers={'content-type': 'text/plain'}, stream=body,
                              request=httpx.Request('POST', URL + '/chat/completions'))
    msg = _call(_Endpoint(_Stream(frames, response=response)))
    assert msg['content'] == 'hi'
    assert not body.read


# ── 3. 非流式 ────────────────────────────────────────────────────────────────

def test_blocking_json_error_body_is_an_error():
    """SDK 把错误体 construct() 成 choices=None 的 ChatCompletion；以前是一句
    'NoneType' object is not subscriptable。"""
    llm_mod.STREAM_ENABLED = False
    ep = _Endpoint(ChatCompletion.construct(code=500, msg='404 NOT_FOUND', success=False))
    with pytest.raises(llm_mod.LLMResponseError) as exc:
        _call(ep)
    assert '404 NOT_FOUND' in str(exc.value)
    assert len(ep.calls) == 1


def test_blocking_non_json_body_is_an_error():
    """非 JSON 的 200（代理回的一页 HTML）SDK 原样返回 str。"""
    llm_mod.STREAM_ENABLED = False
    with pytest.raises(llm_mod.LLMResponseError) as exc:
        _call(_Endpoint('<html>login</html>'))
    assert '不是 JSON' in str(exc.value)


# ── 4. 设置页的「测试」 ───────────────────────────────────────────────────────

def _config_test_with(resp):
    import api.config as api_config

    class _Client:
        def __init__(self, **_kw):
            outer = self

            class _Completions:
                async def create(self, **kwargs):
                    outer.kwargs = kwargs
                    return resp

            self.chat = type('C', (), {'completions': _Completions()})()

    saved = api_config.openai_lib
    api_config.openai_lib = types.SimpleNamespace(AsyncOpenAI=_Client)
    try:
        req = api_config.ServiceTestRequest(
            type='llm', url='https://agent-api.bigmodel.cn/api/agent/managed',
            key='sk-x', model='glm')
        return asyncio.run(api_config.config_test(req))
    finally:
        api_config.openai_lib = saved


def test_config_test_reports_200_error_body():
    """以前 resp.model 是 None 也显示「✓ 成功  模型: None」。"""
    out = _config_test_with(ChatCompletion.construct(code=500, msg='404 NOT_FOUND', success=False))
    assert out['data']['ok'] is False
    assert '404 NOT_FOUND' in out['data']['info']
    assert 'HTTP 200' in out['data']['info']


def test_config_test_still_passes_a_real_completion():
    out = _config_test_with(ChatCompletion.construct(
        model='glm-4.5-air', choices=[{'index': 0, 'message': {'role': 'assistant', 'content': 'hi'}}]))
    assert out['data'] == {'ok': True, 'info': '模型: glm-4.5-air'}


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
