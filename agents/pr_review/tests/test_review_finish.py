"""A cut-off finish_review must never post as a clean review.

The bug: on PR #887 the model wrote a full review naming two real bugs, then
called finish_review in the same response and hit max_tokens. The call arrived
with `summary` alone, the missing `issues` rendered as "No issues found.", and
that went on the PR. Same pattern on about twenty other reviews.

Run from the repo root:

    python -m pytest agents/pr_review/tests -q
"""

import asyncio
import json

from agents.pr_review import review_agent as ra
from agents.pr_review.config import Config
from agents.pr_review.review_trace import ReviewTrace

REVIEW_PROSE = "## Issues\n- **The queue check never fires** (`visitor_site.py:478`). " + "x" * 500


def finish_call(args: dict, call_id: str = "c1") -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": "finish_review", "arguments": json.dumps(args)}}


def make_agent(monkeypatch, responses: list[tuple[dict, dict]]) -> ra.ReviewAgent:
    """A ReviewAgent whose model returns `responses` in order."""
    agent = object.__new__(ra.ReviewAgent)
    agent._cfg = Config(llm_base_url="http://router.invalid", llm_api_key="k",
                        review_max_rounds=10, review_timeout_seconds=600)
    agent._trace = ReviewTrace(None)
    agent._on_round = None
    agent._ctx = None
    agent._facts = ra.PRFacts(repo='r', pr_number=1, base_ref='main')
    agent._deadline = agent._soft_deadline = 0.0
    agent._finish_rejections = 0
    agent._prose_nudged = False
    monkeypatch.setattr(ra, "_system_prompt", lambda *a: "system")
    monkeypatch.setattr(ra, "_context_message", lambda *a: "")
    monkeypatch.setattr(ra.ReviewAgent, "_trace_setup", lambda self, prompt: None)
    sent = []

    async def fake_call(self, client, messages, rnd, tool_choice="auto"):
        sent.append([dict(m) for m in messages])
        return responses.pop(0)

    monkeypatch.setattr(ra.ReviewAgent, "_call_with_retry", fake_call)
    agent.sent = sent
    return agent


def truncated(args: dict, prose: str = "") -> tuple[dict, dict]:
    return ({"role": "assistant", "content": prose, "_finish_reason": "length",
             "tool_calls": [finish_call(args)]}, {"completion_tokens": 32000})


def complete(args: dict) -> tuple[dict, dict]:
    return ({"role": "assistant", "content": "", "_finish_reason": "tool_calls",
             "tool_calls": [finish_call(args, "c2")]}, {})


def test_missing_issues_is_not_rendered_as_clean():
    review = ra._format_review({"summary": "Does things."})
    assert "No issues found" not in review
    assert "incomplete, not clean" in review


def test_explicit_empty_issues_is_clean():
    assert "No issues found." in ra._format_review({"summary": "s", "issues": ""})


def test_cut_off_finish_is_sent_back_and_the_retry_is_posted(monkeypatch):
    agent = make_agent(monkeypatch, [
        truncated({"summary": "Does things."}, prose=REVIEW_PROSE),
        complete({"summary": "Does things.", "issues": "- queue check never fires"}),
    ])
    result = asyncio.run(agent.run())
    assert result.complete
    assert "queue check never fires" in result.markdown
    assert "No issues found" not in result.markdown
    # The model was told why its call was not recorded.
    rejection = [m for m in agent.sent[1] if m.get("role") == "tool"][-1]["content"]
    assert "NOT recorded" in rejection and "output-token limit" in rejection


def test_repeatedly_cut_off_finish_posts_the_prose_marked_incomplete(monkeypatch):
    agent = make_agent(monkeypatch, [
        truncated({"summary": "s"}, prose=REVIEW_PROSE)
        for _ in range(ra.MAX_FINISH_RETRIES + 1)
    ])
    result = asyncio.run(agent.run())
    assert "incomplete, not clean" in result.markdown
    assert "queue check never fires" in result.markdown
    assert "No issues found" not in result.markdown


def test_gateway_refusal_is_marked_refused_and_not_connection_errors():
    assert ra.is_refusal('HTTP 400 ...{"message":"此类会话已被官方拒答，请不要继续尝试，否则将扣除保证金"}')
    assert not ra.is_refusal("ConnectError: [Errno 111] Connection refused")


def test_refused_round_sets_refused(monkeypatch):
    agent = make_agent(monkeypatch, [])

    async def refuse(self, client, messages, rnd, tool_choice="auto"):
        raise RuntimeError('HTTP 400: {"error":{"message":"此类会话已被官方拒答"}}')

    monkeypatch.setattr(ra.ReviewAgent, "_call_with_retry", refuse)
    result = asyncio.run(agent.run())
    assert result.refused and result.stopped_reason == "error"


def prose(text: str) -> tuple[dict, dict]:
    return ({"role": "assistant", "content": text, "_finish_reason": "stop"}, {})


def test_prose_review_is_sent_back_once_for_finish_review(monkeypatch):
    agent = make_agent(monkeypatch, [
        prose(REVIEW_PROSE),
        complete({"summary": "s", "issues": "- queue check never fires"}),
    ])
    result = asyncio.run(agent.run())
    assert result.markdown.startswith("### Summary")
    assert "queue check never fires" in result.markdown
    assert "finish_review" in agent.sent[1][-1]["content"]


def test_prose_twice_is_accepted_as_the_review(monkeypatch):
    agent = make_agent(monkeypatch, [prose(REVIEW_PROSE), prose(REVIEW_PROSE)])
    result = asyncio.run(agent.run())
    assert result.complete and "queue check never fires" in result.markdown


def test_second_opinion_pass_gets_the_first_review(monkeypatch):
    agent = make_agent(monkeypatch, [complete({"summary": "s", "issues": "Nothing to add."})])
    agent._facts = ra.PRFacts(repo="r", pr_number=1, base_ref="main",
                              prior_review="### Issues\n- A", prior_model="claude")
    asyncio.run(agent.run())
    task = agent.sent[0][-1]["content"]
    assert "second opinion" in task and "- A" in task and "`claude`" in task
