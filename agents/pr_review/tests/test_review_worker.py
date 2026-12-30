"""Worker-side review orchestration: refusal fallback and the second opinion.

Run from the repo root:

    python -m pytest agents/pr_review/tests -q
"""

import asyncio

from agents.pr_review import worker
from agents.pr_review.config import Config
from agents.pr_review.review_agent import ReviewResult


class Job:
    id = "j1"


def run(config, outcomes):
    calls = []

    async def run_review(cfg, attempt, **extra):
        calls.append(cfg.llm_model)
        return outcomes[cfg.llm_model]()

    out = asyncio.run(worker._primary_review(Job(), config, run_review))
    return out, calls


def refused():
    return ReviewResult(markdown="", stopped_reason="error", error="拒答",
                        empty=True, refused=True)


def ok(text="### Summary\ns\n\n### Issues\n- X\n\n### Suggestions\nNo suggestions."):
    return ReviewResult(markdown=text)


def test_refused_model_is_never_retried_and_the_fallback_runs_once():
    cfg = Config(llm_model="opus", llm_fallback_model="gpt")
    (result, used, refused_by), calls = run(cfg, {"opus": refused, "gpt": ok})
    assert calls == ["opus", "gpt"]
    assert used.llm_model == "gpt" and refused_by == "opus"
    assert "- X" in result.markdown


def test_refusal_without_fallback_says_so_and_does_not_retry():
    (result, _, _), calls = run(Config(llm_model="opus"), {"opus": refused})
    assert calls == ["opus"]
    assert "declined" in result.markdown and "Not retried" in result.markdown


def test_refused_fallback_is_not_retried_either():
    cfg = Config(llm_model="opus", llm_fallback_model="gpt")
    (result, _, _), calls = run(cfg, {"opus": refused, "gpt": refused})
    assert calls == ["opus", "gpt"]
    assert "`gpt` declined" in result.markdown


def test_second_opinion_keeps_only_its_issues_and_suggestions():
    text = ("### Summary\nsame thing again\n\n### Issues\n- missed bug\n\n"
            "### Suggestions\n- tidy")
    section = worker.second_opinion_section(ok(text), "gpt")
    assert section.startswith("### Second opinion (`gpt`)")
    assert "missed bug" in section and "- tidy" in section
    assert "same thing again" not in section


def test_second_opinion_that_adds_nothing_posts_nothing():
    text = "### Summary\ns\n\n### Issues\nNothing to add.\n\n### Suggestions\nNo suggestions."
    assert worker.second_opinion_section(ok(text), "gpt") == ""
    assert worker.second_opinion_section(refused(), "gpt") == ""
    assert worker.second_opinion_section(
        ReviewResult(markdown="partial", stopped_reason="timeout"), "gpt") == ""
