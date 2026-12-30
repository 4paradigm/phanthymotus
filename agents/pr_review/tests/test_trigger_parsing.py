"""Tests for `/request_bot_review` argument parsing.

The bug these exist for: the help message advertises `jp511` / `jp61`, and its
own combining example is `/request_bot_review force perception jp61`. The token
pattern required a dot, so that exact line parsed to no JetPack variant, fell
back to the 5.11 default, and built the wrong image — successfully, with nothing
on the PR or in the log to say so. So the spellings the help promises are
tested here against the help text itself.

Run from the repo root:

    python -m pytest agents/pr_review/tests -q
"""

import re

import pytest

from agents.pr_review.comments import format_help_message
from agents.pr_review.builder import log_filename
from agents.pr_review.models import (
    SUPPORTED_JP_VERSIONS,
    BuildTarget,
    build_label,
    parse_trigger_command,
    variant_script_args,
)


def parse(line: str) -> dict:
    result = parse_trigger_command(line)
    assert result is not None, f"trigger not recognised in {line!r}"
    return result


# ── JetPack version spellings ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "token,expected",
    [
        ("jp61", "6.1"),
        ("jp6.1", "6.1"),
        ("jp511", "5.11"),
        ("jp5.11", "5.11"),
        ("jp71", "7.1"),
        ("jp7.1", "7.1"),
        ("6.1", "6.1"),
        ("5.11", "5.11"),
        ("7.1", "7.1"),
        ("jetson-jp6.1", "6.1"),
        ("jetson-jp7.1", "7.1"),
        ("jetson-5.11", "5.11"),
        ("JP61", "6.1"),
        ("JP71", "7.1"),
    ],
)
def test_every_accepted_spelling_resolves_to_one_version(token, expected):
    assert parse(f"/request_bot_review {token}")["perception_variants"] == [expected]


def test_a_version_on_its_own_asks_for_perception():
    assert parse("/request_bot_review jp61")["force_targets"] == ["perception"]


def test_the_helps_combining_example_builds_jp61():
    result = parse("/request_bot_review force perception jp61")
    assert result["force"] is True
    assert result["force_targets"] == ["perception"]
    assert result["perception_variants"] == ["6.1"]


@pytest.mark.parametrize(
    "line",
    [
        "/request_bot_review actucore jp61",
        "/request_bot_review jp61 actucore",  # order must not decide this
    ],
)
def test_a_version_next_to_actucore_does_not_also_build_perception(line):
    # It used to: the implication fired inside the arg loop, so asking for
    # actucore at jp6.1 built a perception jp6.1 image nobody asked for.
    result = parse(line)
    assert result["force_targets"] == ["actucore"]
    assert result["perception_variants"] == ["6.1"]


def test_a_version_alongside_core_still_means_perception():
    # core has no JetPack variant, so the version has to be for something else.
    result = parse("/request_bot_review core jp61")
    assert set(result["force_targets"]) == {"core", "perception"}


def test_naming_perception_and_actucore_builds_both_at_the_asked_version():
    result = parse("/request_bot_review perception actucore jp61")
    assert result["force_targets"] == ["perception", "actucore"]
    assert result["perception_variants"] == ["6.1"]


def test_both_versions_can_be_asked_for_at_once():
    result = parse("/request_bot_review jp511 jp61")
    assert result["perception_variants"] == ["5.11", "6.1"]
    assert result["force_targets"] == ["perception"]


def test_a_repeated_version_is_requested_once():
    assert parse("/request_bot_review jp61 jp6.1")["perception_variants"] == ["6.1"]


@pytest.mark.parametrize("token", ["jp7.0", "jp70", "jp4", "jetson-9.9"])
def test_an_unsupported_version_is_dropped_rather_than_passed_to_the_build(token):
    # The build scripts exit 1 on a version they do not know, which would cost
    # the PR its whole job.
    assert parse(f"/request_bot_review {token}")["perception_variants"] == []


def test_an_unsupported_version_is_logged(caplog):
    with caplog.at_level("WARNING"):
        parse("/request_bot_review jp7.0")
    assert "jp7.0" in caplog.text


def test_an_unrecognised_argument_is_logged(caplog):
    with caplog.at_level("WARNING"):
        parse("/request_bot_review jpp61")
    assert "jpp61" in caplog.text


# ── DRIVE OS (dos7) ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("token", ["dos7", "dos70", "dos7.0", "DOS7", "driveos7",
                                   "driveos7.0", "driveos-7", "dos"])
def test_every_driveos_spelling_resolves_to_driveos_7_0(token):
    assert parse(f"/request_bot_review {token}")["perception_variants"] == ["driveos7.0"]


def test_dos7_alone_asks_for_perception_and_next_to_actucore_only_actucore():
    assert parse("/request_bot_review dos7")["force_targets"] == ["perception"]
    assert parse("/request_bot_review actucore dos7")["force_targets"] == ["actucore"]


def test_jetpack_and_driveos_can_be_asked_for_together():
    assert parse("/request_bot_review jp61 dos7")["perception_variants"] == ["6.1", "driveos7.0"]


@pytest.mark.parametrize("token", ["dos8", "dos7.5", "driveos6"])
def test_an_unsupported_driveos_version_is_dropped(token):
    assert parse(f"/request_bot_review {token}")["perception_variants"] == []


def test_a_driveos_variant_builds_with_driveos_version_and_is_labelled_by_its_tag_suffix():
    assert variant_script_args("driveos7.0") == ["--driveos-version", "7.0"]
    assert variant_script_args("6.1") == ["--jp-version", "6.1"]
    assert variant_script_args("7.1") == ["--jp-version", "7.1"]
    assert build_label(BuildTarget.PERCEPTION, None, "driveos7.0") == "perception (driveos7.0)"
    assert build_label(BuildTarget.PERCEPTION, None, "6.1") == "perception (jetson-jp6.1)"
    assert build_label(BuildTarget.PERCEPTION, None, "7.1") == "perception (jetson-jp7.1)"
    assert log_filename(0, BuildTarget.ACTUCORE, None, "driveos7.0") == "0-actucore-driveos7.0.log"
    assert log_filename(0, BuildTarget.ACTUCORE, None, "7.1") == "0-actucore-jetson-jp7.1.log"


def test_the_help_advertises_dos7_and_it_parses():
    help_text = format_help_message()
    assert "/request_bot_review dos7" in help_text
    assert parse("/request_bot_review dos7")["perception_variants"] == ["driveos7.0"]


# ── The help message and the parser must agree ───────────────────────────────


def test_every_version_token_the_help_advertises_actually_parses():
    """The regression that started this: the help taught a spelling the parser
    rejected, so following the documentation built the wrong image."""
    help_text = format_help_message()
    tokens = set(re.findall(r"/request_bot_review\s+([^\n#`]+)", help_text))
    advertised = {
        tok
        for line in tokens
        for tok in line.split()
        if re.fullmatch(r"(?:jetson-)?(?:jp)?\d+(?:\.\d+)?", tok, re.IGNORECASE)
    }
    assert advertised, "help message no longer shows any JetPack token"
    for token in sorted(advertised):
        variants = parse(f"/request_bot_review {token}")["perception_variants"]
        assert variants, f"help advertises {token!r} but the parser drops it"
        assert variants[0] in SUPPORTED_JP_VERSIONS


# ── The other flags, so a regex change cannot quietly eat them ───────────────


def test_flags_and_targets_parse_together():
    result = parse("/request_bot_review force skip-tests core unitree/g1")
    assert result["force"] is True
    assert result["skip_tests"] is True
    assert result["force_targets"] == ["core", "unitree/g1"]
    assert result["perception_variants"] == []


@pytest.mark.parametrize(
    "arg,key",
    [
        ("skip-build", "skip_build"),
        ("build-only", "build_only"),
        ("skip-tests", "skip_tests"),
        ("force", "force"),
        ("help", "help"),
    ],
)
def test_each_flag_sets_its_own_field(arg, key):
    assert parse(f"/request_bot_review {arg}")[key] is True


def test_a_bare_trigger_requests_nothing_in_particular():
    result = parse("/request_bot_review")
    assert result["force_targets"] == []
    assert result["perception_variants"] == []
    assert not any(
        result[k] for k in ("force", "help", "skip_build", "build_only", "skip_tests")
    )


def test_prose_that_merely_mentions_the_trigger_is_not_a_trigger():
    assert parse_trigger_command("you can run /request_bot_review to rebuild") is None


def test_a_quoted_trigger_line_still_counts():
    body = "> /request_bot_review force jp61\n\n感谢审查。"
    assert parse(body)["perception_variants"] == ["6.1"]


# ── build first, review on request ───────────────────────────────────────────

import asyncio

from agents.pr_review import trigger as trig
from agents.pr_review.config import Config


def test_review_token_is_parsed():
    for spelling in ("review", "--review", "-r"):
        assert parse_trigger_command(f"/request_bot_review {spelling}")["review"]
    assert not parse_trigger_command("/request_bot_review")["review"]


class FakeGH:
    def __init__(self):
        self.comments = []

    async def add_reaction(self, *a):
        pass

    async def get_pr(self, repo, n):
        return {"state": "open", "head": {"sha": "a" * 40, "ref": "b"},
                "base": {"ref": "main"}, "title": "t", "body": "", "user": {"login": "u"}}

    async def post_comment(self, repo, n, body):
        self.comments.append(body)
        return 1


class FakeQueue:
    def __init__(self):
        self.jobs = []

    def has_pending_job(self, *a):
        return False

    async def enqueue(self, job):
        self.jobs.append(job)


class FakeStore:
    def __init__(self, prior):
        self.prior = prior

    async def find_jobs_for_commit(self, *a):
        return self.prior


def make(body, prior=(), cfg=None):
    q = FakeQueue()
    cfg = cfg or Config(repo_names=("4paradigm/phanthymotus-driver",))
    asyncio.run(trig.create_job_from_comment(
        "4paradigm/phanthymotus-driver", 7, 1, body, "u", cfg, FakeGH(), q,
        FakeStore(list(prior)), source="poll"))
    return q.jobs[0] if q.jobs else None


def test_bare_trigger_only_builds():
    job = make("/request_bot_review")
    assert job.build_only and job.skip_tests


def test_review_runs_tests_and_review():
    job = make("/request_bot_review review")
    assert not job.build_only and not job.skip_tests


def test_skip_build_still_means_review():
    job = make("/request_bot_review skip-build")
    assert job.skip_build and not job.build_only


def test_review_by_default_flag():
    job = make("/request_bot_review", cfg=Config(
        repo_names=("4paradigm/phanthymotus-driver",), review_by_default=True))
    assert not job.build_only


def test_build_only_prior_does_not_block_a_review():
    built = {"status": "review_done", "finished_at": 1, "options": {"build_only": True}}
    assert make("/request_bot_review review", prior=[built]) is not None
    assert make("/request_bot_review", prior=[built]) is None
    reviewed = {"status": "review_done", "finished_at": 1, "options": {"build_only": False}}
    # An explicit review always runs, even on a reviewed commit — no force.
    assert make("/request_bot_review review", prior=[reviewed]) is not None
    assert make("/request_bot_review", prior=[reviewed]) is None


def test_review_is_still_stopped_by_a_job_in_flight():
    running = {"status": "running", "finished_at": None, "options": {}}
    assert make("/request_bot_review review", prior=[running]) is None


def test_build_only_next_step_comment_asks_for_results_then_review():
    from agents.pr_review.comments import format_review_next_step
    body = format_review_next_step("a" * 40)
    assert "测试结果" in body and "/request_bot_review review" in body
    assert "aaaaaaa" in body


def test_the_agents_own_comments_never_trigger():
    from agents.pr_review.comments import format_review_next_step
    # The next-step comment has `/request_bot_review review` on its own line.
    assert parse_trigger_command(format_review_next_step("a" * 40))["review"]
    assert make(format_review_next_step("a" * 40)) is None


class ClosedGH(FakeGH):
    async def get_pr(self, repo, n):
        pr = await super().get_pr(repo, n)
        pr.update(state="closed", merged_at="2026-12-17T09:31:00Z")
        return pr


def test_closed_pr_gets_a_notice_not_silence():
    gh = ClosedGH()
    q = FakeQueue()
    asyncio.run(trig.create_job_from_comment(
        "4paradigm/phanthymotus-driver", 7, 1, "/request_bot_review review", "u",
        Config(repo_names=("4paradigm/phanthymotus-driver",)), gh, q,
        FakeStore([]), source="poll"))
    assert q.jobs == []
    assert gh.comments and "已合并" in gh.comments[-1]
