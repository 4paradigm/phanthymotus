"""Data models and errors for PR review jobs."""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

logger = logging.getLogger(__name__)


# ── Errors ────────────────────────────────────────────────────────────────────


class ReviewError(Exception):
    """Base for pipeline errors.

    `retryable` decides whether the worker tries again. Conditions caused by
    the PR itself (merge conflict) are terminal — retrying just spends another
    hour reporting the same thing. Infrastructure problems (network, git,
    registry, timeouts) are worth another attempt.
    """

    retryable = True


class MergeConflictError(ReviewError):
    """PR cannot be merged onto main — the author must resolve it."""

    retryable = False


class JobTimeoutError(ReviewError):
    """Job exceeded its whole-job wall-clock budget and is presumed lost."""

    retryable = True


class EmptyReviewError(ReviewError):
    """The reviewer failed and left nothing written behind.

    Terminal on purpose. The review has already been re-tried in place — twice
    over, once per model call and once over the whole loop — so a third pass
    would only rebuild every image again to ask the same broken gateway the same
    question. An error comment says what happened; the placeholder review this
    replaces read as "the reviewer had no comments", which is worse than
    silence.
    """

    retryable = False


# ── Enums ─────────────────────────────────────────────────────────────────────


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    RETRYING = "retrying"
    BUILD_SUCCESS = "build_success"
    BUILD_FAILED = "build_failed"
    REVIEW_DONE = "review_done"
    TIMEOUT = "timeout"
    ERROR = "error"
    CANCELLED = "cancelled"


class BuildTarget(str, Enum):
    CORE = "core"
    PERCEPTION = "perception"
    ACTUCORE = "actucore"
    DRIVER = "driver"


# Perception and actucore are built for Jetson only — that is where they run, so
# neither script takes a `--variant`. What is selectable is the JetPack version,
# which picks the base image and lands in the tag as
# `release.YYMMDD.<sha>-jetson-jp<ver>`.
#
# These are the versions `deploy/build_perception.sh` and
# `deploy/build_actucore.sh` accept; they exit 1 on anything else, so an
# unrecognised one must never reach them.
SUPPORTED_JP_VERSIONS = ("5.11", "6.1", "7.1")
DEFAULT_JP_VERSION = "5.11"

# NVIDIA DRIVE OS lines (Thor on DRIVE OS 7 — the AgiBot A3's ADU). Not a JetPack
# version: the scripts take `--driveos-version` instead and tag
# `-driveos<ver>`. It rides in the same variant slot as a JetPack version, as
# the string `driveos<ver>`, so one job can build e.g. jp6.1 and DRIVE OS 7.0
# side by side. Requested as `dos7` (the jp511-style short form).
SUPPORTED_DRIVEOS_VERSIONS = ("7.0",)
DRIVEOS_VARIANT_PREFIX = "driveos"
DRIVEOS_TOKEN_PATTERN = re.compile(r"^(?:driveos|dos)-?(\d+(?:\.\d+)?)?$", re.IGNORECASE)


def is_driveos_variant(variant: str) -> bool:
    return (variant or "").startswith(DRIVEOS_VARIANT_PREFIX)


def variant_suffix(variant: str) -> str:
    """The tag suffix a variant builds: `jetson-jp6.1` or `driveos7.0`."""
    return variant if is_driveos_variant(variant) else f"jetson-jp{variant}"


def variant_script_args(variant: str) -> list[str]:
    """The build_perception.sh / build_actucore.sh flag that selects it."""
    if is_driveos_variant(variant):
        return ["--driveos-version", variant[len(DRIVEOS_VARIANT_PREFIX):]]
    return ["--jp-version", variant]


def normalize_driveos_version(raw: str | None) -> str | None:
    """`dos7` / `dos70` / `driveos7.0` / bare `dos` → `driveos7.0`; None if unknown.

    A bare `dos` (or a major alone) takes the newest supported release of that
    major — there is one today, so no guess is involved.
    """
    if not raw:
        version = SUPPORTED_DRIVEOS_VERSIONS[-1]
    elif raw in SUPPORTED_DRIVEOS_VERSIONS:
        version = raw
    else:
        by_digits = {v.replace(".", ""): v for v in SUPPORTED_DRIVEOS_VERSIONS}
        version = by_digits.get(raw.replace(".", ""))
        if version is None:
            majors = [v for v in SUPPORTED_DRIVEOS_VERSIONS if v.split(".")[0] == raw]
            version = majors[-1] if majors else None
    return f"{DRIVEOS_VARIANT_PREFIX}{version}" if version else None

# The targets a JetPack version means something for — `worker._build_plan`
# expands exactly these over the requested versions. Core and drivers have no
# variant, so a version token next to them is noise.
JP_VARIANT_TARGETS = frozenset({"perception", "actucore"})


# Statuses from which a job will never advance. Plain strings, because the
# store hands back rows where status is a string, not an enum member.
TERMINAL_STATUSES = frozenset({
    JobStatus.BUILD_FAILED.value,
    JobStatus.REVIEW_DONE.value,
    JobStatus.TIMEOUT.value,
    JobStatus.ERROR.value,
    JobStatus.CANCELLED.value,
})

# Terminal statuses that actually produced an answer for the requester. Only
# these should block a repeat trigger on the same commit.
#
# The rest — cancelled, timeout, error — are terminal but delivered nothing, so
# re-triggering is the correct response to them, not something to refuse. A job
# killed by a restart or by an infrastructure failure must not leave a commit
# permanently un-reviewable.
CONCLUSIVE_STATUSES = frozenset({
    JobStatus.REVIEW_DONE.value,
    JobStatus.BUILD_FAILED.value,
})


class Stage(str, Enum):
    """Where in the pipeline a running job is.

    `status` alone is too coarse: a job sits at RUNNING through a fetch, a
    worktree merge, several builds, and the review. Without this the dashboard
    shows "running" with nothing else for minutes at a time.
    """

    QUEUED = "queued"
    FETCHING = "fetching refs"
    WORKTREE = "preparing worktree"
    DETECTING = "detecting changes"
    BUILDING = "building"
    TESTING = "running tests"
    RULE_CHECKS = "running rule checks"
    LLM_REVIEW = "generating review"
    POSTING = "posting results"
    DONE = "done"


# ── Data ──────────────────────────────────────────────────────────────────────


@dataclass
class BuildResult:
    target: BuildTarget
    driver_path: str | None  # e.g. "unitree/g1", only for DRIVER
    # None means "still building". The worker persists a placeholder row before
    # a build starts so the dashboard has a log pane to tail; encoding that as
    # False made an in-progress build render as FAILED.
    success: bool | None
    image_tag: str  # full image ref when successful
    log_tail: str  # last N lines, for the PR comment
    log_path: str = ""  # full log on disk, for the dashboard
    # Container the target's compose service declares (core's comes from its
    # compose template). Set only when that parses, so it doubles as the signal
    # that run-pr-image.sh will work for this image.
    container_name: str = ""
    # JetPack version for a perception build, "" for core and drivers. Part of
    # the build's identity, not a detail of it: one job can produce two
    # perception images, and only this tells them apart.
    variant: str = ""
    # Git tree hash of the source this image was built from. Two runs of the
    # same PR get different merge commits (a fresh `git merge` each time) but
    # the same tree when nothing changed, which is what makes a build reusable.
    source_tree: str = ""
    # Set when this result was taken from an earlier identical build rather
    # than built in this job: the id of the job that built it.
    reused_from: str = ""
    # Wall clock for the whole script invocation, None while still building.
    # Recorded because "was it slow or was it stuck?" is the first question
    # asked of a long build, and reading it off log timestamps is tedious.
    duration_seconds: float | None = None
    # Why the agent killed this build, if it did: "idle" (went quiet) or "cap"
    # (hit the absolute wall clock). "" for a build that ended on its own,
    # including one that failed to compile — that distinction is the point.
    timeout_kind: str = ""

    def label(self) -> str:
        return build_label(self.target, self.driver_path, self.variant)


@dataclass
class TestResult:
    """One test suite run inside the image built from this PR.

    `status` is five-valued rather than a `success: bool` because the outcomes
    are acted on differently and collapsing them misattributes blame:

        None       still running (placeholder row, same trick as BuildResult)
        "passed"   pytest exited 0
        "failed"   tests ran and some failed — the PR's problem
        "error"    pytest never produced a usable result: the image could not
                   be pulled, pytest could not be installed, collection blew
                   up. The agent's problem, and reporting it as "failed" would
                   put an infrastructure outage on the author's PR
        "skipped"  not run at all, `skip_reason` says why (usually: this PR
                   built no image for that component)
    """

    component: str  # "agent-core" | "perception"
    status: str | None
    # Which image it ran in. Recorded so the comment can say *what* was tested:
    # a green suite means nothing without the ref it ran against.
    image_tag: str = ""
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    errors: int = 0
    total: int = 0
    # "tests/test_x.py::TestY::test_z", from the junit XML. The counts say how
    # bad it is; these say where to look.
    failing_ids: list[str] = field(default_factory=list)
    # Assertion output for the first few failures, for the reviewer's context.
    failure_text: str = ""
    log_tail: str = ""
    log_path: str = ""
    duration_seconds: float | None = None
    # Same contract as BuildResult: "idle" | "cap" | "". A killed suite is not
    # a failing suite.
    timeout_kind: str = ""
    skip_reason: str = ""
    # Failing ids that fail on the base branch too, from re-running the same
    # paths there. A red that main already has is not this PR's finding; the
    # local reviews always made that check by hand.
    preexisting_ids: list[str] = field(default_factory=list)
    # Failing ids that passed when re-run alone on the PR's code — flaky.
    flaky_ids: list[str] = field(default_factory=list)
    # Extra deterministic checks run alongside (driver suites: the repo's
    # scripts/check_service_yml.py), as "name: ok" / "name: FAILED …" lines.
    checks: list[str] = field(default_factory=list)

    def label(self) -> str:
        return f"{self.component} tests"


def build_label(
    target: BuildTarget, driver_path: str | None, variant: str = ""
) -> str:
    """Human name for one build: what the comment and the dashboard both show.

    In one place because a job can now contain two builds of the same target,
    and a label that omits the variant would render them as duplicates.
    """
    name = driver_path or target.value
    if variant:
        return f"{name} ({variant_suffix(variant)})"
    return name


@dataclass
class ReviewJob:
    repo_full_name: str  # "4paradigm/phanthymotus"
    pr_number: int
    pr_head_sha: str
    pr_head_ref: str  # branch name
    pr_base_ref: str  # e.g. "main"
    comment_id: int  # triggering comment
    requester: str  # GitHub username
    source: str = "webhook"  # "webhook" | "poll"
    # Who opened the PR. Distinct from `requester`, who merely typed the trigger
    # and is often a reviewer or the bot operator; the dashboard attributes work
    # to the author, while the acknowledgment comment still thanks the requester.
    pr_author: str = ""
    # The PR's own account of itself. Captured at trigger time off the get_pr
    # response already being fetched, so it costs no extra API call and survives
    # a retry without one.
    pr_title: str = ""
    pr_body: str = ""
    # Summary of what the filter actually fed the reviewer: how many comments
    # survived, how many were dropped, whether the description was usable. Kept
    # on the job so the dashboard does not have to wait for the trace to load.
    pr_context: dict = field(default_factory=dict)

    # Options parsed from the command
    skip_build: bool = False
    build_only: bool = False
    skip_tests: bool = False
    force_targets: list[str] = field(default_factory=list)  # e.g. ["core"]
    # JetPack versions to build perception for, in the order requested. Empty
    # means the default; two entries mean two images from one job.
    perception_variants: list[str] = field(default_factory=list)

    # Runtime state
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: JobStatus = JobStatus.QUEUED
    # Finer-grained progress within RUNNING, plus a free-text detail such as
    # "1/2 unitree/g1" so the dashboard can say what is being built.
    stage: str = Stage.QUEUED.value
    stage_detail: str = ""
    stage_started_at: datetime | None = None
    attempt: int = 0
    attempt_errors: list[str] = field(default_factory=list)
    build_results: list[BuildResult] = field(default_factory=list)
    test_results: list[TestResult] = field(default_factory=list)
    review_text: str = ""
    # Rule-check findings as plain dicts, so they survive persistence and can
    # be rendered by the dashboard rather than only formatted into a comment.
    findings: list[dict] = field(default_factory=list)
    # Deterministic pre-review results, kept so the dashboard and the comment
    # render the same numbers the loop was told about.
    large_files: list[dict] = field(default_factory=list)
    infra_files: list[str] = field(default_factory=list)
    shared_base_files: list[str] = field(default_factory=list)
    # How the review loop ended. A review cut short must not look like a review
    # that found nothing, so this is persisted rather than inferred.
    review_rounds: int = 0
    review_stopped_reason: str = ""
    review_tool_calls: int = 0
    error: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    worktree_path: str = ""
    # The three ids a released image has to be traceable through:
    #
    #   pr_head_sha     what the author pushed
    #   build_ref_sha   worktree HEAD after the PR is merged onto base — the one
    #                   the build scripts shorten into release.YYMMDD.<7hex>, so
    #                   the only id that finds the published image
    #   merge_commit_sha  the commit on the base branch once the PR is merged;
    #                   backfilled by the poller, empty until then
    build_ref_sha: str = ""
    merge_commit_sha: str = ""
    merged_at: str = ""  # ISO8601 from GitHub, alongside merge_commit_sha
    # Acknowledgment comment, edited in place through the job's lifetime.
    progress_comment_id: int | None = None

    def elapsed_seconds(self) -> float | None:
        if self.started_at is None:
            return None
        end = self.finished_at or datetime.now(timezone.utc)
        return (end - self.started_at).total_seconds()

    def stage_elapsed_seconds(self) -> float | None:
        """How long the current stage has been running.

        Surfaced so a stage that is taking unusually long (a slow fetch, a long
        build) is visible as such rather than looking like a hang.
        """
        if self.stage_started_at is None:
            return None
        end = self.finished_at or datetime.now(timezone.utc)
        return (end - self.stage_started_at).total_seconds()

    def set_stage(self, stage: "Stage", detail: str = ""):
        self.stage = stage.value
        self.stage_detail = detail
        self.stage_started_at = datetime.now(timezone.utc)


# ── Command parsing ───────────────────────────────────────────────────────────

TRIGGER = "/request_bot_review"

# A JetPack version token: `jetson-5.11`, `jetson-jp6.1`, `jp5.11`, or the bare
# version. Only perception has variants, so no target prefix is required — and a
# version on its own is taken as a request to build perception.
#
# The dot is optional, because the help message advertises `jp511` / `jp61` and
# that is what people type. Requiring it meant `/request_bot_review force
# perception jp61` — the help's own combining example — parsed to no variant at
# all and silently built the 5.11 default.
JP_TOKEN_PATTERN = re.compile(r"^(?:jetson-)?(?:jp)?(\d+(?:\.\d+)?)$", re.IGNORECASE)

# Dotless spellings, resolved against the supported set rather than by splitting
# digits: `511` is 5.11 only because 5.11 is a version we have, and guessing
# between 5.11 and 51.1 from the string alone is not something to invent.
JP_VERSION_BY_DIGITS = {v.replace(".", ""): v for v in SUPPORTED_JP_VERSIONS}


def normalize_jp_version(raw: str) -> str | None:
    """Map a parsed JetPack token to a supported version, or None if unknown."""
    if raw in SUPPORTED_JP_VERSIONS:
        return raw
    return JP_VERSION_BY_DIGITS.get(raw.replace(".", ""))


def parse_trigger_command(comment_body: str) -> dict | None:
    """Parse a `/request_bot_review` command out of a comment body.

    Returns {"skip_build", "build_only", "skip_tests", "review", "force",
    "force_targets", "perception_variants", "help"}, or None when the comment
    does not contain the trigger.
    """
    if not comment_body:
        return None

    for raw_line in comment_body.splitlines():
        # Tolerate markdown quote/list prefixes, but require the trigger to
        # start the line so it is not picked up from surrounding prose.
        line = raw_line.strip().lstrip(">*- \t")
        if not line.lower().startswith(TRIGGER):
            continue

        args = line[len(TRIGGER):].split()
        result = {
            "skip_build": False,
            "build_only": False,
            "skip_tests": False,
            "review": False,
            "force": False,
            "force_targets": [],
            "perception_variants": [],
            "help": False,
        }
        for arg in args:
            token = arg.strip().strip("`,")
            lowered = token.lower()
            if lowered == "skip-build":
                result["skip_build"] = True
            elif lowered == "build-only":
                result["build_only"] = True
            elif lowered == "skip-tests":
                result["skip_tests"] = True
            elif lowered in ("review", "--review", "-r"):
                # Run the tests and the LLM review too. Without it the job only
                # builds (see trigger.create_job_from_comment).
                result["review"] = True
            elif lowered in ("force", "--force", "-f"):
                # Re-review a commit that was already reviewed.
                result["force"] = True
            elif lowered in ("help", "-h", "--help"):
                result["help"] = True
            elif lowered in ("core", "perception", "actucore"):
                # actucore was accepted by worker._parse_forced_targets but not
                # here, so `/request_bot_review actucore` parsed to an empty
                # force list and silently did nothing.
                result["force_targets"].append(lowered)
            elif DRIVEOS_TOKEN_PATTERN.match(lowered):
                variant = normalize_driveos_version(
                    DRIVEOS_TOKEN_PATTERN.match(lowered).group(1)
                )
                if variant is None:
                    logger.warning(
                        f"Ignoring unsupported DRIVE OS version {token!r} "
                        f"(supported: {', '.join(SUPPORTED_DRIVEOS_VERSIONS)})"
                    )
                    continue
                if variant not in result["perception_variants"]:
                    result["perception_variants"].append(variant)
            elif JP_TOKEN_PATTERN.match(lowered):
                version = normalize_jp_version(
                    JP_TOKEN_PATTERN.match(lowered).group(1)
                )
                if version is None:
                    # Dropped rather than passed through: the build script exits
                    # 1 on an unknown version, which would fail the whole job.
                    # The build-in-progress comment lists what will actually be
                    # built, so the drop is visible on the PR.
                    logger.warning(
                        f"Ignoring unsupported JetPack version {token!r} "
                        f"(supported: {', '.join(SUPPORTED_JP_VERSIONS)})"
                    )
                    continue
                if version not in result["perception_variants"]:
                    result["perception_variants"].append(version)
            elif "/" in token:
                # A driver path such as unitree/g1
                result["force_targets"].append(token)
            else:
                # Never drop a token in silence. The whole point of this bug was
                # that an unrecognised argument left no trace anywhere: the job
                # ran, succeeded, and built something the requester did not ask
                # for.
                logger.warning(
                    f"Ignoring unrecognised {TRIGGER} argument {token!r}"
                )

        # A version on its own means perception — but only when nothing else
        # that has JetPack variants was named. Applied inside the loop it also
        # fired for `actucore jp6.1`, which then built perception too: an
        # unasked-for image, and for jp6.1 an expensive one.
        if result["perception_variants"] and not (
            set(result["force_targets"]) & JP_VARIANT_TARGETS
        ):
            result["force_targets"].append("perception")
        return result

    return None
