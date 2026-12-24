"""The review loop streams, and folds the stream back into one response.

The router waits ~120 s for a non-streaming answer, then fails over to an
upstream that rejects Opus 5.5 requests the first accepts. Streaming gets a
first byte through in seconds. The chunks below are shaped like the router's
own (captured 12-24): tool_call fragments keyed by index, reasoning deltas,
usage in a final chunk with no choices.

Run from the repo root:

    python -m pytest agents/pr_review/tests -q
"""

import asyncio
import json
import time

import httpx
import pytest

from agents.pr_review import review_agent as ra
from agents.pr_review.config import Config
from agents.pr_review.review_trace import ReviewTrace
from agents.pr_review.reviewer import TransientLLMError, assemble_stream


def sse(*chunks, done=True) -> str:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines)


def delta(d=None, finish=None):
    return {"choices": [{"index": 0, "delta": d or {}, "finish_reason": finish}],
            "usage": None}


TOOL_STREAM = sse(
    delta({"role": "assistant", "content": ""}),
    delta({"reasoning_content": "thinking..."}),
    delta({"content": "Looking at "}),
    delta({"content": "the README."}),
    delta({"tool_calls": [{"index": 0, "id": "toolu_1", "type": "function",
                           "function": {"name": "read_file", "arguments": ""}}]}),
    delta({"tool_calls": [{"index": 0, "function": {"arguments": '{"path"'}}]}),
    delta({"tool_calls": [{"index": 0, "function": {"arguments": ': "README.md"}'}}]}),
    delta({"tool_calls": [{"index": 1, "id": "toolu_2", "type": "function",
                           "function": {"name": "list_dir", "arguments": "{}"}}]}),
    delta(finish="tool_calls"),
    {"choices": [], "usage": {"prompt_tokens": 381, "completion_tokens": 195,
                              "prompt_tokens_details": {"cached_tokens": 300}}},
)


def lines(text: str) -> list[str]:
    return text.splitlines()


def test_assemble_joins_content_and_tool_call_fragments():
    data = assemble_stream(lines(TOOL_STREAM))
    msg = data["choices"][0]["message"]
    assert msg["content"] == "Looking at the README."
    assert [c["function"]["name"] for c in msg["tool_calls"]] == ["read_file", "list_dir"]
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"path": "README.md"}
    assert msg["tool_calls"][0]["id"] == "toolu_1"
    assert data["choices"][0]["finish_reason"] == "tool_calls"
    assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == 300
    assert "thinking" not in msg["content"]


def test_a_call_without_arguments_gets_an_empty_object():
    text = sse(delta({"tool_calls": [{"index": 0, "id": "t", "type": "function",
                                      "function": {"name": "file_diff", "arguments": ""}}]}),
               delta(finish="tool_calls"))
    call = assemble_stream(lines(text))["choices"][0]["message"]["tool_calls"][0]
    assert call["function"]["arguments"] == "{}"


def test_error_chunk_is_transient_and_carries_request_id():
    text = sse(delta({"content": "x"}), {"error": {"message": "upstream reset"}},
               done=False)
    with pytest.raises(TransientLLMError, match="upstream reset.*rid-9"):
        assemble_stream(lines(text), "http://r", "rid-9")


def test_truncated_stream_is_transient():
    text = sse(delta({"content": "half"}), done=False)
    with pytest.raises(TransientLLMError, match="ended before"):
        assemble_stream(lines(text))


def test_finish_reason_without_done_is_accepted():
    data = assemble_stream(lines(sse(delta({"content": "ok"}), delta(finish="stop"),
                                     done=False)))
    assert data["choices"][0]["message"]["content"] == "ok"


def make_agent() -> ra.ReviewAgent:
    agent = object.__new__(ra.ReviewAgent)
    agent._cfg = Config(llm_base_url="http://router.invalid", llm_api_key="k",
                        llm_model="claude-code-api/claude-opus-5-5",
                        llm_reasoning_effort="medium")
    agent._trace = ReviewTrace(None)
    agent._endpoint = "http://router.invalid/v1/chat/completions"
    agent._deadline = time.monotonic() + 600
    return agent


def call(replies):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return replies.pop(0)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await make_agent()._call_with_retry(
                c, [{"role": "user", "content": "q"}], 1)
    try:
        out = asyncio.run(go())
    except Exception as e:
        out = e
    return bodies, out


def stream_reply(text, rid="rid-1"):
    return httpx.Response(200, text=text, headers={
        "content-type": "text/event-stream", "x-oneapi-request-id": rid})


def test_call_requests_a_stream_and_returns_the_assembled_message():
    bodies, out = call([stream_reply(TOOL_STREAM)])
    assistant, usage = out
    assert bodies[0]["stream"] is True
    assert bodies[0]["stream_options"] == {"include_usage": True}
    assert [c["function"]["name"] for c in assistant["tool_calls"]] == ["read_file", "list_dir"]
    assert assistant["_request_id"] == "rid-1"
    assert assistant["_finish_reason"] == "tool_calls"
    assert usage["prompt_tokens"] == 381


def test_a_broken_stream_is_retried():
    ra.LLM_RETRY_DELAYS, saved = (0,), ra.LLM_RETRY_DELAYS
    try:
        bodies, out = call([stream_reply(sse(delta({"content": "x"}), done=False)),
                            stream_reply(sse(delta({"content": "ok"}), delta(finish="stop")))])
    finally:
        ra.LLM_RETRY_DELAYS = saved
    assert len(bodies) == 2
    assert out[0]["content"] == "ok"


def test_gateway_ignoring_stream_still_works():
    ok = {"choices": [{"message": {"content": "plain"}, "finish_reason": "stop"}],
          "usage": {"prompt_tokens": 1}}
    _, out = call([httpx.Response(200, json=ok)])
    assert out[0]["content"] == "plain"
