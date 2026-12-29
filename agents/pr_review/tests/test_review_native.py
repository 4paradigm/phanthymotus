"""Claude reviews go over the native Messages API, so prompt caching works.

The router drops `cache_control` when it translates chat-completions into a
Claude request (probed 12-29: zero cache writes and reads in every spelling),
and honours it on its native `/v1/messages`. The events below are shaped like
that endpoint's stream as captured on 12-29: a signed thinking block with empty
text, then text, then a tool_use whose input arrives as JSON fragments.

Run from the repo root:

    python -m pytest agents/pr_review/tests -q
"""

import asyncio
import json
import time

import httpx
import pytest

from agents.pr_review import anthropic_wire as aw
from agents.pr_review import review_agent as ra
from agents.pr_review import tools as tk
from agents.pr_review.config import Config
from agents.pr_review.review_trace import ReviewTrace
from agents.pr_review.reviewer import TransientLLMError

OPUS = "claude-code-api/claude-opus-5-5"


def sse(*events) -> str:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


START = {"type": "message_start", "message": {"usage": {
    "input_tokens": 4, "cache_read_input_tokens": 21100,
    "cache_creation_input_tokens": 164, "output_tokens": 1}}}
THINK = [
    {"type": "content_block_start", "index": 0,
     "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
    {"type": "content_block_delta", "index": 0,
     "delta": {"type": "signature_delta", "signature": "sig-abc"}},
    {"type": "content_block_stop", "index": 0},
]
TEXT = [
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Reading "}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "it."}},
    {"type": "content_block_stop", "index": 1},
]
TOOL = [
    {"type": "content_block_start", "index": 2,
     "content_block": {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {}}},
    {"type": "content_block_delta", "index": 2,
     "delta": {"type": "input_json_delta", "partial_json": '{"path": '}},
    {"type": "content_block_delta", "index": 2,
     "delta": {"type": "input_json_delta", "partial_json": '"README.md"}'}},
    {"type": "content_block_stop", "index": 2},
]


def end(stop, out=143):
    return [{"type": "message_delta", "delta": {"stop_reason": stop},
             "usage": {"output_tokens": out, "output_tokens_details": {"thinking_tokens": 80}}},
            {"type": "message_stop"}]


TOOL_STREAM = sse(START, {"type": "ping"}, *THINK, *TEXT, *TOOL, *end("tool_use"))


# ── wire selection ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model,wire,expected", [
    (OPUS, "auto", "anthropic"),
    ("gpt-5.6-terra", "auto", "openai"),
    (OPUS, "openai", "openai"),
    ("gpt-5.6-terra", "anthropic", "anthropic"),
    (OPUS, "", "anthropic"),
])
def test_wire_follows_the_model_unless_forced(model, wire, expected):
    assert ra.wire_for(Config(llm_model=model, llm_wire=wire)) == expected


@pytest.mark.parametrize("base", [
    "https://router.phanthy.com", "https://router.phanthy.com/",
    "https://router.phanthy.com/v1", "https://router.phanthy.com/v1/chat/completions",
    "https://router.phanthy.com/v1/messages",
])
def test_messages_url_accepts_every_configured_form(base):
    assert aw.messages_url(base) == "https://router.phanthy.com/v1/messages"


# ── request ───────────────────────────────────────────────────────────────────

TRANSCRIPT = [
    {"role": "system", "content": "You review code."},
    {"role": "user", "content": "PR context"},
    {"role": "user", "content": "Review this pull request."},
    {"role": "assistant", "content": "Reading it.", "_finish_reason": "tool_calls",
     "_blocks": [{"type": "thinking", "thinking": "", "signature": "sig-abc"},
                 {"type": "text", "text": "Reading it."},
                 {"type": "tool_use", "id": "toolu_1", "name": "read_file",
                  "input": {"path": "README.md"}}],
     "tool_calls": [{"id": "toolu_1", "type": "function",
                     "function": {"name": "read_file", "arguments": '{"path": "README.md"}'}}]},
    {"role": "tool", "tool_call_id": "toolu_1", "content": "# Title"},
    {"role": "user", "content": "Round 2 of 60."},
]


def body_for(messages, tool_choice="auto", effort="medium"):
    return aw.to_messages_body(ra._sanitize(messages, keep=("_blocks",)), tk.SCHEMAS,
                               tool_choice, model=OPUS, max_tokens=32000, effort=effort)


def test_request_turns_on_caching_and_adaptive_thinking():
    body = body_for(TRANSCRIPT)
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "medium"}
    assert "budget_tokens" not in json.dumps(body)
    assert "temperature" not in body
    assert body["system"] == "You review code."
    assert body["model"] == OPUS and body["stream"] is True


def test_roles_alternate_and_tool_results_lead_their_turn():
    msgs = body_for(TRANSCRIPT)["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert [b["text"] for b in msgs[0]["content"]] == ["PR context", "Review this pull request."]
    last = msgs[2]["content"]
    assert last[0] == {"type": "tool_result", "tool_use_id": "toolu_1", "content": "# Title"}
    assert last[1] == {"type": "text", "text": "Round 2 of 60."}


def test_signed_thinking_is_replayed_verbatim_and_bookkeeping_is_not_sent():
    body = body_for(TRANSCRIPT)
    assert body["messages"][1]["content"][0] == {
        "type": "thinking", "thinking": "", "signature": "sig-abc"}
    assert "_finish_reason" not in json.dumps(body)
    assert "_blocks" not in json.dumps(body)


def test_an_assistant_turn_from_elsewhere_is_rebuilt_from_tool_calls():
    t = [dict(m) for m in TRANSCRIPT]
    del t[3]["_blocks"]
    blocks = body_for(t)["messages"][1]["content"]
    assert blocks == [{"type": "text", "text": "Reading it."},
                      {"type": "tool_use", "id": "toolu_1", "name": "read_file",
                       "input": {"path": "README.md"}}]


def test_tools_are_converted_and_the_list_is_stable_across_rounds():
    a = body_for(TRANSCRIPT)["tools"]
    b = body_for(TRANSCRIPT[:3])["tools"]
    assert a == b       # the cached prefix starts with the tools
    names = [t["name"] for t in a]
    assert tk.FINISH_TOOL in names and "read_file" in names
    assert all(set(t) == {"name", "description", "input_schema"} for t in a)


def test_a_pinned_tool_choice_narrows_the_tools_instead_of_forcing():
    pinned = {"type": "function", "function": {"name": tk.FINISH_TOOL}}
    body = body_for(TRANSCRIPT, tool_choice=pinned)
    assert [t["name"] for t in body["tools"]] == [tk.FINISH_TOOL]
    assert body["tool_choice"] == {"type": "auto"}
    assert body["thinking"] == {"type": "adaptive"}


def test_no_effort_means_no_output_config():
    assert "output_config" not in body_for(TRANSCRIPT, effort="")


# ── response ──────────────────────────────────────────────────────────────────

def test_stream_folds_into_the_chat_completions_shape():
    data = aw.assemble_messages_stream(TOOL_STREAM.splitlines())
    choice = data["choices"][0]
    msg = choice["message"]
    assert choice["finish_reason"] == "tool_calls"
    assert msg["content"] == "Reading it."
    assert msg["tool_calls"][0]["id"] == "toolu_1"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"path": "README.md"}
    assert msg["_blocks"][0] == {"type": "thinking", "thinking": "", "signature": "sig-abc"}
    assert msg["_blocks"][2]["input"] == {"path": "README.md"}


def test_usage_counts_the_whole_prompt_and_reports_cache_reads():
    u = aw.assemble_messages_stream(TOOL_STREAM.splitlines())["usage"]
    assert u["prompt_tokens"] == 4 + 21100 + 164
    assert u["prompt_tokens_details"]["cached_tokens"] == 21100
    assert u["cache_creation_tokens"] == 164
    assert u["completion_tokens"] == 143
    assert u["completion_tokens_details"]["reasoning_tokens"] == 80


@pytest.mark.parametrize("stop,finish", [
    ("end_turn", "stop"), ("max_tokens", "length"), ("refusal", "content_filter")])
def test_stop_reasons_map_to_finish_reasons(stop, finish):
    data = aw.assemble_messages_stream(sse(START, *TEXT, *end(stop)).splitlines())
    assert data["choices"][0]["finish_reason"] == finish


def test_arguments_cut_off_at_max_tokens_become_an_empty_object():
    cut = TOOL[:2] + [{"type": "content_block_stop", "index": 2}]
    data = aw.assemble_messages_stream(sse(START, *cut, *end("max_tokens")).splitlines())
    assert data["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_error_event_is_transient_and_carries_request_id():
    text = sse(START, {"type": "error", "error": {"type": "overloaded_error",
                                                  "message": "Overloaded"}})
    with pytest.raises(TransientLLMError, match="Overloaded.*rid-7"):
        aw.assemble_messages_stream(text.splitlines(), "http://r", "rid-7")


def test_truncated_stream_is_transient():
    with pytest.raises(TransientLLMError, match="ended before"):
        aw.assemble_messages_stream(sse(START, *TEXT).splitlines())


def test_a_non_streamed_message_is_converted_too():
    data = aw.message_to_chat({
        "type": "message", "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "plain"}],
        "usage": {"input_tokens": 3, "cache_read_input_tokens": 10, "output_tokens": 2}})
    assert data["choices"][0]["message"]["content"] == "plain"
    assert data["usage"]["prompt_tokens"] == 13


# ── through the agent ─────────────────────────────────────────────────────────

def make_agent(effort="medium") -> ra.ReviewAgent:
    agent = object.__new__(ra.ReviewAgent)
    agent._cfg = Config(llm_base_url="http://router.invalid", llm_api_key="k",
                        llm_model=OPUS, llm_reasoning_effort=effort)
    agent._trace = ReviewTrace(None)
    agent._wire = "anthropic"
    agent._endpoint = "http://router.invalid/v1/messages"
    agent._deadline = time.monotonic() + 600
    return agent


def drive(agent, replies, messages):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, dict(request.headers), json.loads(request.content)))
        status, text = replies.pop(0)
        ctype = "text/event-stream" if status == 200 else "application/json"
        return httpx.Response(status, text=text, headers={
            "content-type": ctype, "x-oneapi-request-id": "rid-1"})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await agent._call_with_retry(c, messages, 1)
    try:
        out = asyncio.run(go())
    except Exception as e:
        out = e
    return seen, out


def test_agent_calls_messages_and_keeps_blocks_for_the_next_round():
    agent = make_agent()
    seen, out = drive(agent, [(200, TOOL_STREAM)], TRANSCRIPT[:3])
    path, hdrs, body = seen[0]
    assert path == "/v1/messages"
    assert hdrs["anthropic-version"] == aw.ANTHROPIC_VERSION
    assert "stream_options" not in body
    assistant, usage = out
    assert assistant["_finish_reason"] == "tool_calls"
    assert assistant["_blocks"][0]["signature"] == "sig-abc"
    assert usage["prompt_tokens_details"]["cached_tokens"] == 21100

    # Round two replays round one's assistant turn with its signed thinking.
    history = TRANSCRIPT[:3] + [assistant, {"role": "tool", "tool_call_id": "toolu_1",
                                            "content": "# Title"}]
    seen, _ = drive(agent, [(200, sse(START, *TEXT, *end("end_turn")))], history)
    replay = seen[0][2]["messages"][1]["content"]
    assert replay[0] == {"type": "thinking", "thinking": "", "signature": "sig-abc"}
    assert seen[0][2]["messages"][2]["content"][0]["type"] == "tool_result"


def test_a_refusal_surfaces_as_one_so_the_worker_falls_back():
    seen, out = drive(make_agent(), [(200, sse(START, *TEXT, *end("refusal")))],
                      TRANSCRIPT[:3])
    assert isinstance(out, RuntimeError) and ra.is_refusal(str(out))
    assert len(seen) == 1       # never retried: retrying a refusal is penalised


def test_thinking_rejection_retries_without_effort():
    rejection = ('{"type":"error","error":{"type":"invalid_request_error","message":'
                 '"Claude Opus 5.5 requires thinking.type=adaptive without budget_tokens"}}')
    seen, out = drive(make_agent(), [(400, rejection),
                                     (200, sse(START, *TEXT, *end("end_turn")))],
                      TRANSCRIPT[:3])
    assert out[0]["content"] == "Reading it."
    assert seen[0][2]["output_config"] == {"effort": "medium"}
    assert "output_config" not in seen[1][2]
