"""Claude Opus 5.5 accepts adaptive thinking only, and the router sometimes
rewrites our request into the form it rejects.

From 12-18 (LLM_MODEL moved to claude-opus-5-5) about a third of reviews died
mid-loop on a plain "auto" round with
`Claude Opus 5.5 requires thinking.type=adaptive without budget_tokens`. We
never send `budget_tokens`. These tests pin the two defences: an explicit
adaptive config on Claude models, and one immediate retry without
`reasoning_effort` when that 400 comes back anyway.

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

REJECTION = ('{"error":{"message":"Claude Opus 5.5 requires thinking.type=adaptive '
             'without budget_tokens","type":"invalid_request_error","param":"",'
             '"code":"REQUEST_NOT_SUPPORTED"}}')
OK = {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 1}}


def make_agent(model: str, effort: str = "medium") -> ra.ReviewAgent:
    agent = object.__new__(ra.ReviewAgent)
    agent._cfg = Config(llm_base_url="http://router.invalid", llm_api_key="k",
                        llm_model=model, llm_reasoning_effort=effort)
    agent._trace = ReviewTrace(None)
    agent._endpoint = "http://router.invalid/v1/chat/completions"
    agent._deadline = time.monotonic() + 600
    return agent


def run(agent, replies: list[tuple[int, str]],
        rid: str = "") -> tuple[list[dict], object]:
    """Drive one _call_with_retry against canned (status, body) replies."""
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        status, text = replies.pop(0)
        headers = {"content-type": "application/json"}
        if rid:
            headers["x-oneapi-request-id"] = rid
        return httpx.Response(status, text=text, headers=headers)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await agent._call_with_retry(c, [{"role": "user", "content": "q"}], 1)

    try:
        out = asyncio.run(go())
    except Exception as e:      # returned so tests can assert on it
        out = e
    return bodies, out


def test_claude_requests_carry_adaptive_thinking_and_effort():
    bodies, out = run(make_agent("claude-code-api/claude-opus-5-5"),
                      [(200, json.dumps(OK))])
    assert out[0]["content"] == "done"
    assert bodies[0]["thinking"] == {"type": "adaptive"}
    assert bodies[0]["reasoning_effort"] == "medium"
    assert "budget_tokens" not in json.dumps(bodies[0])
    # Opus 5.5 rejects any non-default temperature on the failover path.
    assert "temperature" not in bodies[0]


def test_non_claude_models_get_no_thinking_field():
    bodies, _ = run(make_agent("gpt-5.6-terra"), [(200, json.dumps(OK))])
    assert "thinking" not in bodies[0]
    assert bodies[0]["reasoning_effort"] == "medium"
    assert bodies[0]["temperature"] == 0.3


def test_thinking_rejection_retries_once_without_reasoning_effort():
    bodies, out = run(make_agent("claude-code-api/claude-opus-5-5"),
                      [(400, REJECTION), (200, json.dumps(OK))])
    assert out[0]["content"] == "done"
    assert len(bodies) == 2
    assert "reasoning_effort" in bodies[0]
    assert "reasoning_effort" not in bodies[1]
    assert bodies[1]["thinking"] == {"type": "adaptive"}
    assert "temperature" not in bodies[1]


def test_thinking_rejection_twice_surfaces_the_error():
    bodies, out = run(make_agent("claude-code-api/claude-opus-5-5"),
                      [(400, REJECTION), (400, REJECTION)])
    assert isinstance(out, RuntimeError) and "budget_tokens" in str(out)
    assert len(bodies) == 2


def test_other_400s_still_fail_on_the_first_attempt():
    bodies, out = run(make_agent("claude-code-api/claude-opus-5-5"),
                      [(400, '{"error":{"message":"invalid model"}}')])
    assert isinstance(out, RuntimeError) and "invalid model" in str(out)
    assert len(bodies) == 1


def test_router_request_id_is_kept_on_success_and_failure():
    """The router operator traces a call to its upstream channel by this id."""
    agent = make_agent("claude-code-api/claude-opus-5-5")
    bodies, out = run(agent, [(200, json.dumps(OK))], rid="2026122407553090443")
    assert out[0]["_request_id"] == "2026122407553090443"
    # bookkeeping only: never sent back to the gateway
    assert all("_request_id" not in m for m in ra._sanitize([out[0]]))

    bodies, out = run(make_agent("claude-code-api/claude-opus-5-5"),
                      [(400, REJECTION), (400, REJECTION)], rid="rid-400")
    assert "[x-oneapi-request-id: rid-400]" in str(out)


def test_no_request_id_header_changes_nothing():
    bodies, out = run(make_agent("claude-code-api/claude-opus-5-5"),
                      [(400, '{"error":{"message":"invalid model"}}')])
    assert "x-oneapi-request-id" not in str(out)


def test_relaxed_sticks_for_the_rest_of_the_review():
    """One rejection is enough: later rounds must not pay the same 400 again."""
    agent = make_agent("claude-code-api/claude-opus-5-5")
    first, out = run(agent, [(400, REJECTION), (200, json.dumps(OK))])
    assert out[0]["content"] == "done"
    assert "reasoning_effort" in first[0] and "reasoning_effort" not in first[1]
    later, out = run(agent, [(200, json.dumps(OK))])
    assert out[0]["content"] == "done"
    assert len(later) == 1
    assert "reasoning_effort" not in later[0]
    assert later[0]["thinking"] == {"type": "adaptive"}


def test_a_fresh_review_starts_with_effort_again():
    agent = make_agent("claude-code-api/claude-opus-5-5")
    run(agent, [(400, REJECTION), (200, json.dumps(OK))])
    bodies, _ = run(make_agent("claude-code-api/claude-opus-5-5"), [(200, json.dumps(OK))])
    assert bodies[0]["reasoning_effort"] == "medium"
