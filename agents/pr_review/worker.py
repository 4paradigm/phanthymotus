"""Worker — runs the review pipeline for one job, with timeout and retry.

Retry policy: a job that exceeds `job_timeout_seconds` is presumed lost and
retried, as are infrastructure failures (network, git, registry). Conditions
caused by the PR itself are terminal and reported immediately — a merge
conflict or a genuinely broken build is the answer, not something to retry.

Job state is written through to the store at each transition, so the dashboard
survives a restart and shows in-flight work as it happens.
"""

import asyncio
import dataclasses
import re
import logging
from datetime import datetime, timezone
from pathlib import Path

from . import comments
from .build_detector import detect_targets
from .builder import (
    build_actucore,
    build_core,
    build_driver,
    build_perception,
    container_name_from_service_yaml,
    log_filename,
    read_service_yaml,
    service_yaml_path,
)
from .config import Config
from .git_workspace import GitWorkspaceManager
from .github_client import GitHubClient
from .models import (
    DEFAULT_JP_VERSION,
    BuildResult,
    BuildTarget,
    EmptyReviewError,
    JobStatus,
    ReviewError,
    ReviewJob,
    Stage,
    TestResult,
    build_label,
)
from .components import build_context
from .tester import (
    TEST_IDX_BASE,
    failure_context,
    plan_suites,
    run_suite,
    summarize_for_review,
    test_log_filename,
)
from .pr_context import PRContext, build_pr_context
from .review_agent import PRFacts, ReviewAgent
from .repo_tools import RepoRefs, Views, linked_prs
from .review_trace import ReviewTrace
from .reviewer import infra_files, large_files, run_rule_checks
from .store import JobStore

logger = logging.getLogger(__name__)

# Marks a timeout reason string, so the final status can distinguish a lost
# job from a hard error without threading an extra flag through the loop.
TIMEOUT_PREFIX = "Job timed out"

# How many times the review loop is started over when it comes back with
# nothing written. Two, because the interesting failure is a gateway blip that
# survived the per-call retries — an outage long enough to eat two whole loops
# is not going to be fixed by a third.
REVIEW_ATTEMPTS = 2


# ── Entry point: retry wrapper ─────────────────────────────────────────────────


async def run_job(
    job: ReviewJob,
    config: Config,
    github_client: GitHubClient,
    workspace_mgr: GitWorkspaceManager,
    store: JobStore,
):
    """Run a job, retrying on timeout or infrastructure failure."""
    job.started_at = datetime.now(timezone.utc)

    for attempt in range(1, config.max_attempts + 1):
        job.attempt = attempt
        job.status = JobStatus.RUNNING
        await store.save_job(job)

        if attempt > 1:
            logger.info(
                f"Job {job.id}: attempt {attempt}/{config.max_attempts} "
                f"for {job.repo_full_name}#{job.pr_number}"
            )

        try:
            await asyncio.wait_for(
                _run_once(job, config, github_client, workspace_mgr, store),
                timeout=config.job_timeout_seconds,
            )
            # A terminal state was reached and reported inside the pipeline
            # (review posted, or a real build failure). Either way, done.
            job.finished_at = datetime.now(timezone.utc)
            await _cleanup(job, workspace_mgr)
            await store.save_job(job)
            return

        except asyncio.TimeoutError:
            minutes = config.job_timeout_seconds // 60
            reason = (
                f"{TIMEOUT_PREFIX}: exceeded {config.job_timeout_seconds}s "
                f"({minutes} min) without completing — presumed lost."
            )
            retryable = True

        except ReviewError as e:
            reason = str(e)
            retryable = e.retryable

        except asyncio.CancelledError:
            # Agent is shutting down — do not retry, do not comment. The queue's
            # shutdown path notifies the PR and persists the final state.
            job.status = JobStatus.CANCELLED
            job.finished_at = datetime.now(timezone.utc)
            await _cleanup(job, workspace_mgr)
            raise

        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
            retryable = True
            logger.exception(f"Job {job.id} attempt {attempt} raised")

        # This attempt failed. Record it and clean up before deciding.
        job.attempt_errors.append(reason)
        job.error = reason
        await _cleanup(job, workspace_mgr)

        if not retryable:
            job.status = JobStatus.ERROR
            job.finished_at = datetime.now(timezone.utc)
            await store.save_job(job)
            await _report(
                job, github_client,
                comments.format_error(job.pr_head_sha, reason),
            )
            return

        if attempt < config.max_attempts:
            job.status = JobStatus.RETRYING
            await store.save_job(job)
            await _report(
                job, github_client,
                comments.format_retrying(
                    job.pr_head_sha, attempt, config.max_attempts,
                    reason, config.retry_backoff_seconds,
                ),
            )
            await asyncio.sleep(config.retry_backoff_seconds)
        else:
            job.status = (
                JobStatus.TIMEOUT
                if reason.startswith(TIMEOUT_PREFIX)
                else JobStatus.ERROR
            )
            job.finished_at = datetime.now(timezone.utc)
            await store.save_job(job)
            logger.error(
                f"Job {job.id} failed after {config.max_attempts} attempts: {reason}"
            )
            await _report(
                job, github_client,
                comments.format_final_failure(
                    job.pr_head_sha, config.max_attempts, job.attempt_errors,
                ),
            )
            return


# ── The pipeline itself ────────────────────────────────────────────────────────


# Bound builds and test runs across all workers, separately: a qemu build of
# perception takes several GB and every core it can get, a test container a few
# hundred MB and one core (see Config). Created on first use so they bind to the
# running event loop.
_build_slots: asyncio.Semaphore | None = None
_test_slots: asyncio.Semaphore | None = None


def _build_slot(config) -> asyncio.Semaphore:
    global _build_slots
    if _build_slots is None:
        _build_slots = asyncio.Semaphore(max(1, config.max_concurrent_builds))
    return _build_slots


def _test_slot(config) -> asyncio.Semaphore:
    global _test_slots
    if _test_slots is None:
        _test_slots = asyncio.Semaphore(max(1, config.max_concurrent_tests))
    return _test_slots


async def _run_once(
    job: ReviewJob,
    config: Config,
    github_client: GitHubClient,
    workspace_mgr: GitWorkspaceManager,
    store: JobStore,
):
    """One attempt at the full pipeline.

    Raises on failure. Returns normally once a terminal state has been reached
    and reported (review posted, or build failure reported).

    Each step advances `job.stage` and persists it. That is what makes a long
    fetch or a long build legible on the dashboard instead of showing "running"
    with nothing else for minutes.
    """
    base_ref = job.pr_base_ref or "main"

    # 1. Fetch just this PR's base branch and head ref
    job.set_stage(Stage.FETCHING, base_ref)
    await store.save_job(job)
    await workspace_mgr.fetch_for_pr(job.repo_full_name, job.pr_number, base_ref)

    # 2. Create an isolated worktree with the PR merged onto the base
    job.set_stage(Stage.WORKTREE, f"{base_ref} + PR #{job.pr_number}")
    await store.save_job(job)
    worktree, build_ref_sha = await workspace_mgr.create_worktree(
        job.repo_full_name, job.pr_number, job.pr_head_sha, base_ref
    )
    job.worktree_path = str(worktree)
    # Recorded now because the worktree — and with it this commit — is removed
    # when the job ends.
    job.build_ref_sha = build_ref_sha

    # 3. Determine what changed
    job.set_stage(Stage.DETECTING)
    await store.save_job(job)
    changed_files = await workspace_mgr.get_changed_files(worktree, base_ref)
    if not changed_files:
        await _report(
            job, github_client, comments.format_no_changes(job.pr_head_sha)
        )
        job.status = JobStatus.REVIEW_DONE
        job.set_stage(Stage.DONE)
        return

    if job.force_targets:
        targets, driver_paths = _parse_forced_targets(job.force_targets)
    else:
        # The worktree is probed for driver.yaml/Dockerfile, so newly added
        # vendors are picked up without editing a provider list.
        targets, driver_paths = detect_targets(
            job.repo_full_name, changed_files, worktree
        )

    # 4. Build
    if not job.skip_build and targets:
        # The plan is resolved before the comment goes out so the comment names
        # the exact images that will be built — including one line per JetPack
        # version when perception is built for more than one.
        plan = _build_plan(job, targets, driver_paths)
        await _report(
            job, github_client,
            comments.format_building(
                job.requester, job.pr_head_sha,
                [build_label(t, dp, v) for t, dp, v in plan],
            ),
        )

        async with _build_slot(config):
            tree = await _source_tree(worktree)
        reusable = await _reusable(job, plan, tree, store)
        results = await _execute_builds(job, plan, worktree, config, store,
                                        source_tree=tree, reusable=reusable)
        job.build_results = results
        await store.save_job(job)

        # The build result is posted before the tests run and is never rewritten
        # afterwards. Somebody is reading this comment to pull an image and
        # deploy it; replacing its body minutes later would move the refs and
        # the deploy instructions out from under them. It says tests are coming
        # instead, so a reader knows to expect a second comment.
        planned = _planned_test_components(job, results, config)
        await _report(
            job, github_client,
            comments.format_build_result(
                job.pr_head_sha, results, tests_pending=planned
            ),
        )

        # Tests run before the build-failure return, so a job where core built
        # and perception did not still gets core's suite. plan_suites only
        # picks components whose own build succeeded.
        async with _test_slot(config):
            test_results = await _run_tests(job, results, worktree, config, store,
                                            changed_files)
        if any(t.status not in (None, "skipped") for t in test_results):
            await _post(
                job, github_client,
                comments.format_test_result(job.pr_head_sha, test_results),
            )

        if any(not r.success for r in results):
            # A real build failure — terminal and already reported. Not
            # retried: the author needs to fix the code, and rebuilding the
            # same commit twice more would just burn an hour saying the same.
            job.status = JobStatus.BUILD_FAILED
            job.set_stage(Stage.DONE)
            return

        job.status = JobStatus.BUILD_SUCCESS
        await store.save_job(job)

    elif not job.skip_build:
        await _report(
            job, github_client,
            comments.format_no_build_needed(job.pr_head_sha),
        )

    # 5. Review
    if job.build_only:
        # The build is all that was asked for. Say what comes next, so an
        # author who never asked for a review knows the step exists and what
        # the reviewer expects to see first: a real-machine result.
        await _post(job, github_client,
                    comments.format_review_next_step(job.pr_head_sha))
    else:
        job.set_stage(Stage.RULE_CHECKS)
        await store.save_job(job)
        diff_stat = await workspace_mgr.get_diff_stat(worktree, base_ref)
        findings = run_rule_checks(
            changed_files, diff_stat, worktree, config.large_file_threshold_kb
        )
        # Kept on the job (not just formatted into the comment) so the
        # dashboard can render them and they survive a restart.
        job.findings = [
            {"severity": f.severity, "file": f.file, "message": f.message}
            for f in findings
        ]

        job.set_stage(Stage.LLM_REVIEW, config.llm_model)
        await store.save_job(job)

        # The loop reads the worktree itself rather than being handed the diff:
        # a large PR would otherwise build a prompt past the model's context,
        # which is what max_diff_lines was papering over.
        big = large_files(
            changed_files, worktree, config.large_file_threshold_kb
        )
        infra, shared = infra_files(changed_files)
        job.large_files = [{"file": f, "bytes": n} for f, n in big]
        job.infra_files = infra
        job.shared_base_files = shared

        # The PR's own account of itself. Fetched here rather than at trigger
        # time so the reviewer sees the discussion as it stands when it runs —
        # a job can sit in the queue behind a 20-minute build.
        pr_ctx = await _build_pr_context(job, github_client, config)
        job.pr_context = {
            "description_missing": pr_ctx.description_missing,
            "comments_used": len(pr_ctx.comments),
            "comments_total": pr_ctx.comments_total,
            "comments_dropped": pr_ctx.comments_dropped,
        }

        # What the reviewer may read beyond the checkout: main of every repo
        # this service watches, this PR's head, and any PR its text links to.
        views = await _review_views(job, config, workspace_mgr, worktree, pr_ctx)

        # Retried in place rather than by failing the job: the worktree is
        # already here and the images are already built, so a second pass costs
        # one review while a job-level retry would rebuild and re-publish every
        # image to ask the same question again.
        component_ctx = build_context(
            job.repo_full_name, targets, driver_paths, changed_files
        )

        def make_facts(**extra) -> PRFacts:
            return PRFacts(
                repo=job.repo_full_name,
                pr_number=job.pr_number,
                base_ref=base_ref,
                changed_files=changed_files,
                diff_stat=diff_stat,
                large_files=big,
                infra_files=infra,
                shared_base_files=shared,
                context=pr_ctx,
                test_summary=summarize_for_review(job.test_results),
                test_failure_text=failure_context(
                    job.test_results, config.test_context_max_chars
                ),
                repos_text=views.describe(),
                **extra,
            )

        async def run_review(cfg, attempt, **extra):
            return await ReviewAgent(
                cfg, worktree, component_ctx, make_facts(**extra),
                # Records what the loop did, streamed to disk so the dashboard
                # can follow a review in progress rather than only see the
                # verdict. A second-opinion pass appends to the same trace.
                trace=ReviewTrace(store.review_trace_path(job.id)),
                on_round=_round_reporter(job, store, cfg.llm_model),
                attempt=attempt,
                views=views,
            ).run()

        result, review_cfg, refused_by = await _primary_review(
            job, config, run_review)

        second_model = config.second_opinion_model
        if (second_model and second_model != review_cfg.llm_model
                and second_model != refused_by and not result.empty
                and not result.refused and result.complete):
            second = await run_review(
                dataclasses.replace(config, llm_model=second_model), 1,
                prior_review=result.markdown, prior_model=review_cfg.llm_model,
            )
            addendum = second_opinion_section(second, second_model)
            if addendum:
                result.markdown += "\n\n" + addendum

        if refused_by and not result.refused:
            result.markdown = (
                f"> Reviewed by `{review_cfg.llm_model}`: `{refused_by}` declined "
                "this PR (upstream policy refusal).\n\n" + result.markdown
            )
        job.review_text = result.markdown
        job.review_rounds = result.rounds
        job.review_stopped_reason = result.stopped_reason
        job.review_tool_calls = result.tool_calls

        if result.empty:
            # A wholly empty review is never posted. The placeholder reads as
            # "the reviewer had no comments", which is worse than an error
            # comment saying what happened — and on PR #174 the comment that got
            # posted invited a retrigger, which reproduced it 21 times.
            #
            # Note the asymmetry with the in-place retry above, which stays
            # error-only on purpose. An `error` is the gateway having a bad
            # minute and a second pass may well work. A `max_rounds` or
            # `timeout` exit is deterministic — same files, same caps, same
            # budget — so a second pass would spend the whole review budget
            # reproducing it exactly. EmptyReviewError is non-retryable, so this
            # posts one error comment and rebuilds nothing.
            await store.save_job(job)
            why = result.error or f"stopped on {result.stopped_reason}"
            raise EmptyReviewError(
                f"the reviewer produced nothing after {REVIEW_ATTEMPTS} "
                f"attempts: {why}"
            )

        job.set_stage(Stage.POSTING)
        await store.save_job(job)
        # The review is its own comment — the progress comment keeps the build
        # result, which stays useful to refer back to.
        await github_client.post_comment(
            job.repo_full_name,
            job.pr_number,
            comments.format_review(findings, job.review_text, job),
        )

    job.status = JobStatus.REVIEW_DONE
    job.set_stage(Stage.DONE)


# ── Helpers ───────────────────────────────────────────────────────────────────


async def _primary_review(job, config, run_review):
    """The main review, with in-place retries and the refusal fallback.

    Returns (result, config it ran with, model that refused or "").
    """
    review_cfg = config
    refused_by = ""
    result = None
    for review_attempt in range(1, REVIEW_ATTEMPTS + 1):
        result = await run_review(review_cfg, review_attempt)
        if result.refused:
            # Never the same model again: the gateway charges the deposit
            # for repeated attempts at a refused conversation. One pass with
            # the fallback model instead, said so on the PR.
            fallback = config.llm_fallback_model
            if not refused_by and fallback and fallback != review_cfg.llm_model:
                refused_by = review_cfg.llm_model
                logger.warning(f"Job {job.id}: {refused_by} declined this PR "
                               f"({result.error}); reviewing with {fallback}")
                review_cfg = dataclasses.replace(config, llm_model=fallback)
                continue
            result.markdown = (
                f"_`{review_cfg.llm_model}` declined to review this PR "
                "(upstream policy refusal). Not retried: the gateway "
                "penalises repeated attempts at a refused conversation._"
            )
            result.empty = False
            break
        # Anything the model actually wrote is worth posting, even from a
        # loop that ended badly — so only a wholly empty failure repeats.
        if not (result.stopped_reason == "error" and result.empty):
            break
        if review_attempt < REVIEW_ATTEMPTS:
            logger.warning(
                f"Job {job.id}: review produced nothing "
                f"({result.error or 'unknown error'}) — starting over "
                f"({review_attempt + 1}/{REVIEW_ATTEMPTS})"
            )
    return result, review_cfg, refused_by


def second_opinion_section(result, model: str) -> str:
    """The second model's additions as a section, or "" when it adds nothing.

    Only its Issues and Suggestions are kept — the summary would repeat the
    first review's. A pass that failed, was refused or found nothing posts
    nothing, so the comment never carries an empty or error-only addendum.
    """
    if result is None or result.refused or result.empty or not result.complete:
        return ""
    text = result.markdown
    issues = _section(text, "Issues")
    suggestions = _section(text, "Suggestions")
    nothing = ("", "no issues found.", "nothing to add.", "no suggestions.")
    parts = []
    if issues.strip().lower() not in nothing:
        parts.append(issues.strip())
    if suggestions.strip().lower() not in nothing:
        parts.append("**Suggestions**\n" + suggestions.strip())
    if not parts:
        return ""
    return (f"### Second opinion (`{model}`)\n"
            "_Only what the review above missed or got wrong._\n\n"
            + "\n\n".join(parts))


def _section(markdown: str, name: str) -> str:
    m = re.search(rf"^### {name}\n(.*?)(?=^### |\Z)", markdown, re.S | re.M)
    return m.group(1) if m else ""


async def _review_views(job, config, workspace_mgr, worktree, pr_ctx) -> Views:
    """Pin the refs a review may read and wrap them for the tools."""
    texts = [pr_ctx.title, pr_ctx.description] + [c.get("body", "") for c in pr_ctx.comments]
    linked = linked_prs(texts, tuple(config.repo_names), job.repo_full_name, job.pr_number)
    repos = {}
    for full in config.repo_names:
        refs = ["main"]
        if full == job.repo_full_name:
            refs.append(f"pull/{job.pr_number}")
        refs += linked.get(full, [])
        pinned = await workspace_mgr.pin_refs(full, refs)
        if pinned:
            repos[full.split("/")[-1]] = RepoRefs(workspace_mgr.bare_path(full), pinned)
    return Views(job.repo_full_name.split("/")[-1], repos, Path(worktree))


async def _build_pr_context(
    job: ReviewJob, github_client: GitHubClient, config: Config
) -> PRContext:
    """Title, description and discussion, filtered and bounded.

    A failure here degrades the review rather than failing it: losing the
    author's context is worse than nothing, but far better than losing the whole
    review to one flaky API call.
    """
    raw_comments = []
    try:
        raw_comments = await github_client.list_pr_comments(
            job.repo_full_name, job.pr_number
        )
    except Exception as e:
        logger.warning(f"Job {job.id}: could not fetch PR discussion: {e}")

    ctx = build_pr_context(
        job.pr_title,
        job.pr_body,
        raw_comments,
        max_chars=config.pr_context_max_chars,
        max_comments=config.pr_context_max_comments,
        deploy_authors=tuple(config.deploy_approval_authors),
    )
    logger.info(
        f"Job {job.id}: PR context — description {len(ctx.description)} chars"
        f"{' (MISSING)' if ctx.description_missing else ''}, "
        f"{len(ctx.comments)} of {ctx.comments_total} comments"
    )
    return ctx


def _round_reporter(job: ReviewJob, store: JobStore, model: str):
    """Persist per-round progress, so the dashboard shows the review moving.

    Without this the overview sits on a static "generating review" for the whole
    loop, which is indistinguishable from a hang.
    """
    async def report(n: int, total: int):
        job.set_stage(Stage.LLM_REVIEW, f"{model} · round {n}/{total}")
        await store.save_job(job)
    return report


def _build_plan(
    job: ReviewJob,
    targets: list[BuildTarget],
    driver_paths: list[str],
) -> list[tuple[BuildTarget, str | None, str]]:
    """Expand targets into the individual builds to run, in order.

    Perception and actucore expand over the requested JetPack versions — one job
    can produce two images — and default to a single build at
    `DEFAULT_JP_VERSION`. Core and drivers have no variant.
    """
    plan: list[tuple[BuildTarget, str | None, str]] = []
    for target in targets:
        if target == BuildTarget.DRIVER:
            plan.extend((target, dp, "") for dp in driver_paths)
        elif target in (BuildTarget.PERCEPTION, BuildTarget.ACTUCORE):
            versions = job.perception_variants or [DEFAULT_JP_VERSION]
            plan.extend((target, None, v) for v in versions)
        else:
            plan.append((target, None, ""))
    return plan


def _planned_test_components(
    job: ReviewJob, build_results: list[BuildResult], config: Config
) -> list[str]:
    """Which suites the build comment should announce as coming next.

    Computed before the run so the announcement names what will actually
    happen — a component with no image is not promised and then silently
    dropped.
    """
    if not config.tests_enabled or job.skip_tests:
        return []
    return [
        component
        for component, _ref, skip_reason in plan_suites(build_results, config)
        if not skip_reason
    ]


async def _run_tests(
    job: ReviewJob,
    build_results: list[BuildResult],
    worktree: Path,
    config: Config,
    store: JobStore,
    changed_files: list[str] | None = None,
) -> list[TestResult]:
    """Run the suites for whatever this job built. Never raises.

    Non-blocking has to mean non-blocking: a bug in the junit parser, a docker
    daemon hiccup, an unreadable log — none of it may cost the PR its review,
    which is the thing the author actually asked for.
    """
    if not config.tests_enabled or job.skip_tests:
        return []
    try:
        return await _execute_tests(job, build_results, worktree, config, store,
                                    changed_files)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception(f"Job {job.id}: test stage failed, continuing to review")
        return []


async def _execute_tests(
    job: ReviewJob,
    build_results: list[BuildResult],
    worktree: Path,
    config: Config,
    store: JobStore,
    changed_files: list[str] | None = None,
) -> list[TestResult]:
    """Run each planned suite in sequence, persisting each result.

    Same discipline as _execute_builds: stage detail per suite, a placeholder
    row written before the run so the dashboard has a log pane to tail, then an
    overwrite with the verdict.
    """
    plan = plan_suites(build_results, config)
    if not plan:
        return []

    log_dir = store.log_dir_for(job.id)
    log_dir.mkdir(parents=True, exist_ok=True)
    junit_dir = log_dir / "tests"

    results: list[TestResult] = []
    for n, (component, image_ref, skip_reason) in enumerate(plan):
        idx = TEST_IDX_BASE + n
        log_path = log_dir / test_log_filename(idx, component)

        if skip_reason:
            result = TestResult(
                component=component, status="skipped", skip_reason=skip_reason
            )
            await store.save_test_result(job.id, idx, result)
            results.append(result)
            continue

        job.set_stage(Stage.TESTING, f"{n + 1}/{len(plan)} {component}")
        await store.save_job(job)
        await store.save_test_result(
            job.id, idx,
            TestResult(
                component=component, status=None, image_tag=image_ref,
                log_path=str(log_path),
            ),
        )

        result = await run_suite(
            component, image_ref, job.id, worktree, config, log_path, junit_dir,
            changed_files=changed_files, base_ref=job.pr_base_ref,
        )
        await store.save_test_result(job.id, idx, result)
        results.append(result)

    job.test_results = results
    await store.save_job(job)
    return results


async def _source_tree(worktree: Path) -> str:
    """Tree hash of what is about to be built, or "" if git cannot say."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "git", "rev-parse", "HEAD^{tree}", cwd=str(worktree),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await proc.communicate()
        return out.decode().strip() if proc.returncode == 0 else ""
    except OSError:
        return ""


async def _image_exists(ref: str) -> bool:
    """Whether the registry still has `ref`. Any doubt counts as no."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker", "buildx", "imagetools", "inspect", ref,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        return await asyncio.wait_for(proc.wait(), timeout=60) == 0
    except (OSError, asyncio.TimeoutError):
        return False


async def _reusable(job, plan, tree: str, store) -> dict:
    """Earlier successful builds of this PR from the identical source tree.

    Keyed by (target, driver path, variant). Covers both cases where the same
    source is built again: a job interrupted by a restart and run again, and a
    `review` request on a commit that a build-only job already built — the
    normal flow since builds became the default. An image no longer in the
    registry is not reused.
    """
    if not tree:
        return {}
    wanted = {(t, d, v) for t, d, v in plan}
    found: dict = {}
    for b in await store.reusable_builds(job.repo_full_name, job.pr_number, tree):
        key = (b.target, b.driver_path, b.variant or "")
        if key in wanted and key not in found and await _image_exists(b.image_tag):
            found[key] = b
    if found:
        logger.info(f"Job {job.id}: reusing {len(found)} build(s) of tree {tree[:10]}")
    return found


async def _execute_builds(
    job: ReviewJob,
    plan: list[tuple[BuildTarget, str | None, str]],
    worktree: Path,
    config: Config,
    store: JobStore,
    source_tree: str = "",
    reusable: dict | None = None,
) -> list[BuildResult]:
    """Build each planned target in sequence, persisting each result.

    Each build streams to its own log file under the job's log directory, so the
    dashboard can tail an in-progress build and the full output outlives the
    80-line tail that goes into the PR comment.
    """
    log_dir = store.log_dir_for(job.id)
    log_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for idx, (target, driver_path, variant) in enumerate(plan):
        label = build_label(target, driver_path, variant)
        log_path = log_dir / log_filename(idx, target, driver_path, variant)

        job.set_stage(Stage.BUILDING, f"{idx + 1}/{len(plan)} {label}")
        await store.save_job(job)

        # Persist a placeholder row *before* the build runs. The dashboard
        # builds its log panes from build_results, so without this there is no
        # pane to tail until the build has already finished — which is exactly
        # when live tailing stops being useful.
        #
        # success=None, not False: this row means "building", and False rendered
        # as a FAILED pill next to a job that was still running fine.
        await store.save_build_result(
            job.id, idx,
            BuildResult(
                target=target,
                driver_path=driver_path,
                success=None,
                image_tag="",
                log_tail="",
                log_path=str(log_path),
                variant=variant,
            ),
        )

        prior = (reusable or {}).get((target, driver_path, variant or ""))
        if prior is not None:
            # Same source, image still in the registry: nothing to build. The
            # log pane points at the run that built it.
            result = dataclasses.replace(
                prior, log_tail=f"Reused {prior.image_tag}: built from the same "
                f"source tree ({source_tree[:10]}) by job {prior.reused_from}.",
                duration_seconds=0.0)
            results.append(result)
            await store.save_build_result(job.id, idx, result)
            continue
        if target == BuildTarget.CORE:
            result = await build_core(worktree, config, log_path)
        elif target == BuildTarget.PERCEPTION:
            result = await build_perception(worktree, config, log_path, variant)
        elif target == BuildTarget.ACTUCORE:
            result = await build_actucore(worktree, config, log_path, variant)
        else:
            result = await build_driver(worktree, driver_path, config, log_path)

        result.source_tree = source_tree
        results.append(result)

        # Note which container the target declares, while the worktree still
        # exists. Its presence is what tells the comment that run-pr-image.sh
        # will work — for core too, which run-pr-image.sh swaps in place.
        rel = service_yaml_path(target, driver_path)
        if result.success and result.image_tag and rel:
            svc = read_service_yaml(worktree, rel)
            if svc:
                result.container_name = container_name_from_service_yaml(svc)
            else:
                logger.info(f"{label}: no service.yml at {rel}")

        # Overwrites the placeholder (UNIQUE(job_id, idx) + INSERT OR REPLACE).
        await store.save_build_result(job.id, idx, result)

    return results


def _parse_forced_targets(
    force_targets: list[str],
) -> tuple[list[BuildTarget], list[str]]:
    """Resolve user-specified targets from the trigger command."""
    targets: list[BuildTarget] = []
    driver_paths: list[str] = []
    for t in force_targets:
        if t == "core":
            targets.append(BuildTarget.CORE)
        elif t == "perception":
            targets.append(BuildTarget.PERCEPTION)
        elif t == "actucore":
            targets.append(BuildTarget.ACTUCORE)
        elif "/" in t:
            targets.append(BuildTarget.DRIVER)
            driver_paths.append(t)
    return list(dict.fromkeys(targets)), driver_paths


async def _post(job: ReviewJob, github_client: GitHubClient, body: str):
    """Post a *new* comment, leaving the progress comment alone.

    Used for test results. They deliberately do not go through `_report`: that
    rewrites the progress comment, and the build result living there is what
    somebody is reading while they pull an image and deploy it. Replacing that
    body under them — minutes later, when the suites finish — moves the image
    refs and the deploy instructions they were using.
    """
    try:
        await github_client.post_comment(job.repo_full_name, job.pr_number, body)
    except Exception as e:
        logger.warning(f"Job {job.id}: failed to post test results: {e}")


async def _report(job: ReviewJob, github_client: GitHubClient, body: str):
    """Update the job's status comment, falling back to posting a new one.

    Everything funnels through the acknowledgment comment created at trigger
    time, so a PR gets one comment tracking progress rather than one per stage.
    Reporting must never break the pipeline, so failures are logged only.
    """
    try:
        if job.progress_comment_id is not None:
            await github_client.edit_comment(
                job.repo_full_name, job.progress_comment_id, body
            )
        else:
            job.progress_comment_id = await github_client.post_comment(
                job.repo_full_name, job.pr_number, body
            )
    except Exception as e:
        logger.warning(f"Job {job.id}: failed to report status to GitHub: {e}")


async def _cleanup(job: ReviewJob, workspace_mgr: GitWorkspaceManager):
    """Remove the worktree so a retry starts from a clean tree."""
    if not job.worktree_path:
        return
    try:
        await workspace_mgr.remove_worktree(
            job.repo_full_name, Path(job.worktree_path)
        )
    except Exception as e:
        logger.warning(f"Job {job.id}: failed to remove worktree: {e}")
    finally:
        job.worktree_path = ""
