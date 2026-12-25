"""PR comment formatting.

Lives in its own module so both `trigger` (acknowledgment) and `worker`
(progress / results) can format comments without importing each other.
"""

from .builder import split_image_ref
from .models import BuildResult, BuildTarget, TestResult
from .reviewer import Finding

# Marker prefixed to every bot comment, so bot comments are identifiable.
BOT_MARKER = "<!-- pr-review-agent -->"

# GitHub rejects an issue comment body over 65536 characters with a 422. That
# would lose the entire failure report — the one comment the author most needs —
# so failed build logs are budgeted against it rather than cut to a fixed line
# count. The margin absorbs the surrounding table and the wrappers.
GITHUB_COMMENT_LIMIT = 65536
COMMENT_BUDGET = 60000
# Below this a log fragment is too small to show the error with any context, so
# many-failure jobs (a driver PR touching a dozen drivers) link to the dashboard
# instead of padding the comment with a dozen unreadable snippets.
MIN_USEFUL_LOG_CHARS = 1500
# A failing suite can name hundreds of tests; past the first few the list stops
# being a pointer and starts being the log.
MAX_LISTED_FAILING_TESTS = 20

MODE_LABELS = {
    (False, False): "Build + Review",
    (True, False): "Review only (build skipped)",
    (False, True): "Build only (review skipped)",
    (True, True): "No-op",
}


def format_ack(
    requester: str,
    head_sha: str,
    skip_build: bool,
    build_only: bool,
    source: str,
    skip_tests: bool = False,
) -> str:
    """Immediate acknowledgment posted when a job is accepted.

    This same comment is edited in place to show build progress and results,
    so a PR gets one comment that tracks progress rather than one per stage.
    """
    # Appended rather than folded into MODE_LABELS: that table exists to name
    # four modes, and a third key dimension would make it eight rows to say one
    # extra word.
    mode = MODE_LABELS.get((skip_build, build_only), "Build + Review")
    if skip_tests:
        mode += " · tests skipped"
    source_label = "polling" if source == "poll" else "webhook"

    return f"""{BOT_MARKER}
## PR Review Agent

Request from @{requester} accepted — starting review.

| | |
|---|---|
| Commit | `{head_sha[:7]}` |
| Mode | {mode} |
| Triggered via | {source_label} |
| Status | Queued |
"""


def format_building(
    requester: str,
    head_sha: str,
    labels: list[str],
) -> str:
    """Build-in-progress state.

    Takes the resolved build plan rather than the targets, so a perception build
    for two JetPack versions is announced as two builds — which is what will
    happen, and how long it will take.
    """
    listed = ", ".join(f"`{n}`" for n in labels) if labels else "None"
    return f"""{BOT_MARKER}
## PR Review Agent

| | |
|---|---|
| Commit | `{head_sha[:7]}` |
| Build targets | {listed} |
| Status | Building... |

Builds usually take 5–20 minutes, and longer when something compiles from source.
This comment will be updated when done, and the test suites run after that — as
their own comment, so the build result stays put once you have it.
"""


def format_build_result(
    head_sha: str,
    results: list[BuildResult],
    tests_pending: list[str] | None = None,
) -> str:
    """Final build state — success or failure, with logs for failures.

    `tests_pending` names the suites that will run next, so the reader knows a
    second comment is coming. The results themselves go in that separate
    comment (`format_test_result`) rather than being folded back in here: this
    body is what somebody is reading while they pull an image and deploy it,
    and rewriting it minutes later would move the refs and the deploy
    instructions out from under them.
    """
    rows = []
    for r in results:
        name = r.label()
        took = _fmt_took(r.duration_seconds)
        if r.success:
            _, tag = split_image_ref(r.image_tag)
            version = f"`{tag}`" if tag else "—"
            rows.append(
                f"| {name} | :white_check_mark: Success | {version} | {took} |"
            )
        elif r.timeout_kind:
            rows.append(f"| {name} | :hourglass: Killed | — | {took} |")
        else:
            rows.append(f"| {name} | :x: Failed | — | {took} |")

    table = (
        "| Target | Status | Version | Took |\n"
        "|--------|--------|---------|------|\n" + "\n".join(rows)
    )

    all_ok = all(r.success for r in results)
    killed = [r for r in results if r.timeout_kind]
    if all_ok:
        headline = "All builds succeeded."
    elif killed and not [r for r in results if not r.success and not r.timeout_kind]:
        headline = "A build did not finish — the agent stopped it. See below."
    else:
        headline = "Build failed. See the collapsed logs below."

    body = f"""{BOT_MARKER}
## PR Review Agent — Build Result

Commit: `{head_sha[:7]}`

{headline}

{table}
"""

    # A killed build is not a failed build, and reading the log tail alone would
    # suggest the last compiler line was the error. Said before the logs so it is
    # visible without expanding them.
    for r in killed:
        took = _fmt_took(r.duration_seconds)
        if r.timeout_kind == "idle":
            body += (
                f"\n> :hourglass: `{r.label()}` was killed for going quiet, not "
                f"for failing to build: it ran for {took} and then produced no "
                f"output for long enough to be presumed stuck. The log below "
                f"ends where it went silent. If this build legitimately goes "
                f"quiet for that long, raise `BUILD_IDLE_TIMEOUT_SECONDS`.\n"
            )
        else:
            body += (
                f"\n> :hourglass: `{r.label()}` hit the absolute build time "
                f"limit after {took} and was killed while still producing "
                f"output. Raise `BUILD_TIMEOUT_SECONDS` if this build is meant "
                f"to take that long.\n"
            )

    # Full refs, so the image can be pulled or deployed without hunting through
    # the log for it.
    built = [r for r in results if r.success and r.image_tag]
    if built:
        body += "\n### Images\n\n"
        for r in built:
            name = r.label()
            body += f"**{name}**\n```\n{r.image_tag}\n```\n"
        body += _deploy_help(built)

    missing_ref = [r for r in results if r.success and not r.image_tag]
    if missing_ref:
        names = ", ".join(r.label() for r in missing_ref)
        body += (
            f"\n> Built successfully, but the image reference could not be read "
            f"from the build log for: {names}. Check the full log on the "
            f"dashboard.\n"
        )

    if tests_pending:
        listed = ", ".join(f"`{n}`" for n in tests_pending)
        body += (
            f"\n### Tests\n\nRunning {listed} inside the image(s) above — the "
            f"results will arrive as a **separate comment**, so nothing here "
            f"changes. They do not block the review.\n"
        )

    # Logs last, and sharing whatever the rest of the comment left over: the
    # author reads the log to fix the build, so it gets the space, but the table
    # and image refs above it must survive intact. Splitting the remainder
    # equally keeps the total inside the limit by construction, rather than
    # relying on the client's truncation backstop.
    failed = [r for r in results if not r.success and r.log_tail]
    if failed:
        share = (COMMENT_BUDGET - len(body)) // len(failed)
        if share >= MIN_USEFUL_LOG_CHARS:
            for r in failed:
                body += _log_details(r.label(), r.log_tail, share)
        else:
            names = ", ".join(f"`{r.label()}`" for r in failed)
            body += (
                f"\n> {len(failed)} builds failed — too many to include their "
                f"logs here without cutting each to a few unreadable lines. "
                f"Open the dashboard for the full log of each: {names}.\n"
            )

    if not all_ok:
        body += (
            "\nPush a fix and comment `/request_bot_review` again to retrigger.\n"
        )

    return body


def format_test_result(head_sha: str, tests: list[TestResult]) -> str:
    """Test results, as their own comment.

    Separate from the build comment on purpose. That one is what somebody is
    reading while they pull an image and deploy it, and the suites finish
    minutes after it is posted — rewriting it then would move the image refs
    and the deploy commands out from under them. It is also simpler: the logs
    here get the whole comment budget instead of competing with a failed
    build's.

    Returns "" when nothing actually ran: a PR that built no images has nothing
    to say about tests, and a table of "not run" rows on every `skip-build` job
    is noise that trains people to ignore it. Those rows are still persisted
    and shown on the dashboard.
    """
    ran = [t for t in tests if t.status not in (None, "skipped")]
    if not ran:
        return ""

    rows = []
    for t in tests:
        took = _fmt_took(t.duration_seconds)
        if t.status == "passed":
            verdict = ":white_check_mark: Passed"
        elif t.status == "failed":
            verdict = f":x: {t.failed + t.errors} failed"
        elif t.status == "skipped":
            verdict = ":heavy_minus_sign: Not run"
        elif t.timeout_kind:
            verdict = ":hourglass: Killed"
        else:
            verdict = ":warning: Could not run"
        rows.append(
            f"| {t.component} | {verdict} | {t.passed} | {t.failed} | {took} |"
        )

    images = sorted({t.image_tag for t in ran if t.image_tag})
    ran_in = (
        "\n".join(f"- `{ref}`" for ref in images)
        if images else "- (image reference unavailable)"
    )

    body = f"""{BOT_MARKER}
## PR Review Agent — Test Results

Commit: `{head_sha[:7]}`

| Suite | Result | Passed | Failed | Took |
|-------|--------|--------|--------|------|
{chr(10).join(rows)}

Run inside the image(s) built from this commit, so these are this PR's code on
the Python it actually ships:

{ran_in}
"""

    # Said explicitly, because a red X next to a review that got posted anyway
    # reads as a bug in the agent rather than a deliberate policy.
    if any(t.status == "failed" for t in tests):
        body += (
            "\n> Test failures do not block the review — the review is posted "
            "either way, and was generated with these failures as context.\n"
        )

    # An `error` is ours, not the PR's, and saying so stops the author hunting
    # for a bug they did not write.
    for t in tests:
        if t.status == "error":
            body += (
                f"\n> :warning: `{t.component}` could not be run: "
                f"{t.skip_reason or 'no verdict'}. This is an agent-side "
                f"problem, not a finding about this PR.\n"
            )
        elif t.status == "skipped":
            body += f"\n> `{t.component}` not run — {t.skip_reason}\n"

    for t in tests:
        for check in t.checks:
            if "FAILED" in check:
                body += f"\n> :x: `{t.component}`: {check.splitlines()[0]}\n"
    failing = [(t, t.failing_ids) for t in tests if t.failing_ids]
    if failing:
        body += "\n<details>\n<summary>Failing tests</summary>\n\n"
        for t, ids in failing:
            body += f"**{t.component}**\n\n"
            flaky, pre = set(t.flaky_ids), set(t.preexisting_ids)
            for test_id in ids[:MAX_LISTED_FAILING_TESTS]:
                note = (" — passed when re-run (flaky)" if test_id in flaky
                        else " — also fails on the base branch" if test_id in pre
                        else "")
                body += f"- `{test_id}`{note}\n"
            if len(ids) > MAX_LISTED_FAILING_TESTS:
                body += f"- … and {len(ids) - MAX_LISTED_FAILING_TESTS} more\n"
            body += "\n"
        body += "</details>\n"

    # Logs get the whole budget here — no failed build to share it with, which
    # is the other reason this is its own comment.
    bad = [t for t in tests if t.status in ("failed", "error") and t.log_tail]
    if bad:
        share = (COMMENT_BUDGET - len(body)) // len(bad)
        if share >= MIN_USEFUL_LOG_CHARS:
            for t in bad:
                body += _log_details(t.label(), t.log_tail, share, "run")
        else:
            names = ", ".join(f"`{t.label()}`" for t in bad)
            body += (
                f"\n> Logs omitted — too long to include here. Open the "
                f"dashboard for the full output of: {names}.\n"
            )

    body += (
        "\n---\n<sub>Tests run automatically after each build. "
        "`/request_bot_review skip-tests` to skip them.</sub>\n"
    )
    return body


def _fmt_took(seconds: float | None) -> str:
    """A build's wall clock, for the result table. "—" while still building.

    Minutes are the unit that matters here: a build is either a few minutes or
    the better part of an hour, and seconds-only would read as a raw number for
    every real build.
    """
    if seconds is None:
        return "—"
    s = max(0, int(seconds))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def _log_details(name: str, log_tail: str, budget: int, kind: str = "build") -> str:
    """One collapsed log, trimmed only if it cannot fit.

    The whole tail goes in when there is room. Sending the author to the
    dashboard for the actual error is friction at the moment they are most
    blocked, and a truncated log is worse than none: it reads as though the
    build stopped where the text stops.

    When it does not fit, the *end* is kept — that is where the failure is — and
    the omission is stated, with a pointer to the full log.
    """
    lines = log_tail.splitlines()
    # `budget` also has to cover this wrapper and the summary line.
    room = budget - 400
    dropped = 0

    if len(log_tail) > room:
        kept: list[str] = []
        total = 0
        for line in reversed(lines):
            total += len(line) + 1
            if total > room and kept:
                break
            kept.append(line)
        kept.reverse()
        dropped = len(lines) - len(kept)
        lines = kept

    text = "\n".join(lines)
    # A single line can be longer than the whole budget — a build step echoing a
    # one-line JSON blob, or a progress bar written without newlines. Trimming by
    # line cannot help there, so cut characters and keep the end.
    cut_mid_line = len(text) > room
    if cut_mid_line:
        text = text[-room:]

    where = "full log on the dashboard"
    omitted = f"{dropped} earlier line{'' if dropped == 1 else 's'} omitted"
    if dropped and cut_mid_line:
        note = f"last {len(lines)} lines, cut mid-line — {omitted}; {where}"
    elif dropped:
        note = (
            f"last {len(lines)} lines — {omitted} to stay under GitHub's "
            f"comment limit; {where}"
        )
    elif cut_mid_line:
        note = f"tail only — this log has no line breaks to cut on; {where}"
    else:
        note = f"complete log, {len(lines)} line{'' if len(lines) == 1 else 's'}"

    # A four-backtick fence, because build output can itself contain ``` — an
    # npm or docker step echoing a README would otherwise close the block early
    # and spill the rest of the log into the comment as markup.
    return f"""
<details><summary>{name} {kind} log ({note})</summary>

````
{text}
````

</details>
"""


def _deploy_help(built: list[BuildResult]) -> str:
    """How to run a freshly built image.

    Leads with run-pr-image.sh, which pulls the image, reads the compose
    service fragment out of `/deploy/service.yml`, and starts it from a
    standalone compose file. That keeps the same tool production uses (compose,
    at /opt/phanthy-motus/docker-compose.yml) instead of a hand-written
    `docker run`, and means the flags each service declares — privileged, host
    networking, device mounts — are used exactly as its author wrote them.

    Given as a curl one-liner against the hosted copy, not as
    `./deploy/run-pr-image.sh`, which is what this used to print. The script
    was committed to phanthymotus and phanthymotus-driver, one copy each, and
    the machine the reviewer runs it on is a rig or a robot with a deployed
    image and no checkout of either — so the path named a file that was not
    there. The two copies had also drifted apart, and the comment described the
    behaviour of whichever one happened to be fixed. There is now one copy, at
    motus.phanthy.com, and install.sh also drops it at
    /opt/phanthy-motus/run-pr-image.sh.

    Core gets the same command. It cannot run beside the agent already on the
    machine, so the script swaps the image into the running agent-core
    container instead, and `--down` restores the host's image. Its block says
    so, because "replaces what is running" is not what the others do.
    """
    out = "\n### Try it\n"

    runnable = [r for r in built if r.container_name]
    for r in runnable:
        name = r.label()
        if r.target == BuildTarget.CORE:
            out += f"""
**{name}**

```bash
curl -fsSL https://motus.phanthy.com/run-pr-image.sh | sudo bash -s -- {r.image_tag}
```

Agent Core cannot run beside the one already on the machine, so this replaces
the running `{r.container_name}` with this image in place — drivers and
perception keep running. It stays until `--down agent-core`, which puts the
host's own image back; `--logs agent-core` and `--status` work as for the
others. Files hot-copied into the old container (`docker cp`) do not survive
the swap.
"""
            continue
        out += f"""
**{name}**

```bash
curl -fsSL https://motus.phanthy.com/run-pr-image.sh | sudo bash -s -- {r.image_tag}
```

Then `--logs {r.container_name}`, `--status`, `--down`, after the `--` the same
way. Starts container `{r.container_name}`, and `--down` removes it and the
generated compose file completely. Several images can be under test at once —
each gets its own compose project, so starting one leaves the others alone;
name the container to say which one a command applies to, or omit it while
only one is running.

`--shell` is the exception: it needs a terminal on stdin, which the pipe
occupies. Use the copy `install.sh` leaves on the machine — `sudo bash
/opt/phanthy-motus/run-pr-image.sh --shell {r.container_name}` — or just
`docker exec -it {r.container_name} bash`.
"""

    # A build whose checkout declared no container — not expected for any
    # target, but the image is still installable from the console.
    undeclared = [r for r in built if not r.container_name]
    if undeclared:
        names = ", ".join(r.label() for r in undeclared)
        out += f"""
**{names}** — no compose service declared in the checkout, so there is no
command for it here. Deploy it from the web console's deploy panel.
"""

    if runnable:
        out += """
That script is for a throwaway test and leaves the host's real deployment
untouched. For a lasting one, deploy from the web console — it merges the same
service fragment into the host's compose file, so the container survives a
reboot.
"""

    out += """
Once this PR is approved, the version becomes installable from the web console.
"""
    return out


def format_review_next_step(head_sha: str) -> str:
    """Closing comment for a build-only job: test it, report it, then ask for review."""
    return f"""{BOT_MARKER}
## PR Review Agent — 下一步

`{head_sha[:7]}` 已完成构建，本次**没有**运行测试和代码评审。

如果你用上面的镜像在真机上测试成功了：

1. 在本 PR 里评论你的测试结果：在哪台机器上测的、测了什么、结果如何（日志、截图或视频都可以）。
2. 然后评论下面这条命令，运行测试用例和代码评审：

```
/request_bot_review review
```

评审会把你的真机测试结果作为依据之一；会动硬件的改动，没有真机结果通常不能合并。
"""


def format_no_build_needed(head_sha: str) -> str:
    """No buildable changes detected — proceeding straight to review."""
    return f"""{BOT_MARKER}
## PR Review Agent

| | |
|---|---|
| Commit | `{head_sha[:7]}` |
| Build targets | None (changes do not touch a buildable component) |
| Status | Generating review... |
"""


def format_review(findings: list[Finding], review_text: str, job=None) -> str:
    """The substantive code review, posted as its own comment.

    `job` carries the deterministic results (large files, infrastructure) and how
    the review loop ended. Optional so a caller with only text still works.
    """
    body = f"""{BOT_MARKER}
## PR Review Agent — Code Review

{review_text}
"""

    if job is not None:
        body += _format_large_files(job)
        body += _format_infra(job)
        # One line, no logs. This comment is often read on its own — it is a
        # separate comment from the build one — and a reviewer should not have
        # to scroll up to learn a suite was red.
        body += _format_test_summary(getattr(job, "test_results", None) or [])

    if findings:
        body += "\n### Rule Checks\n\n"
        for f in findings:
            icon = {
                "error": ":x:",
                "warning": ":warning:",
                "info": ":information_source:",
            }.get(f.severity, ":grey_question:")
            body += f"- {icon} `{f.file}` — {f.message}\n"

    if job is not None:
        body += _format_review_budget(job)

    body += "\n---\n<sub>Generated automatically by PR Review Agent.</sub>\n"
    return body


def _format_test_summary(tests: list[TestResult]) -> str:
    """One line per suite for the review comment. Logs stay in the build one."""
    ran = [t for t in tests if t.status not in (None, "skipped")]
    if not ran:
        return ""
    body = "\n### Tests\n\n"
    for t in tests:
        if t.status == "skipped":
            body += f"- {t.component} — not run ({t.skip_reason})\n"
        elif t.status == "error":
            body += f"- {t.component} — could not be run ({t.skip_reason})\n"
        elif t.status == "failed":
            body += (
                f"- {t.component} — {t.passed} passed, "
                f"**{t.failed + t.errors} failed** "
                f"(details in the test results comment above)\n"
            )
        elif t.status == "passed":
            body += f"- {t.component} — {t.passed} passed\n"
    return body


def _format_large_files(job) -> str:
    """Added/modified files over the size limit, listed separately.

    Its own section because the ask is that these are impossible to miss: large
    assets belong in COS and fetched at build time, not committed.
    """
    entries = getattr(job, "large_files", None) or []
    if not entries:
        return ""
    out = "\n### Large files\n\n"
    for e in entries:
        out += f"- :x: `{e['file']}` — **{e['bytes'] / 1024:.0f}KB**\n"
    out += (
        "\nFiles this size should live in COS "
        "(`agi-phanthy-dev-1252788780.cos.ap-beijing.myqcloud.com/public/`) and "
        "be fetched at build time — see how `unitree/g1` pulls cyclonedds via a "
        "Dockerfile `ARG`. Note `.gitignore` covers only images, so nothing "
        "stops a large file being committed except this check.\n"
    )
    return out


def _format_infra(job) -> str:
    """Infrastructure files touched, shared bases called out first."""
    infra = getattr(job, "infra_files", None) or []
    if not infra:
        return ""
    shared = set(getattr(job, "shared_base_files", None) or [])
    out = "\n### Infrastructure changes\n\n"
    for f in infra:
        if f in shared:
            out += (
                f"- :rotating_light: `{f}` — **shared**: affects every component "
                "built on it, across both repositories\n"
            )
        else:
            out += f"- :warning: `{f}`\n"
    out += (
        "\nInfrastructure changes are held to a minimal-change standard: only "
        "modify when necessary, and do not grow the image.\n"
    )
    return out


def _format_review_budget(job) -> str:
    """Say when the review stopped early — silence would read as 'all clear'."""
    reason = getattr(job, "review_stopped_reason", "") or ""
    rounds = getattr(job, "review_rounds", 0) or 0
    tools = getattr(job, "review_tool_calls", 0) or 0
    if not reason:
        return ""

    note = ""
    if reason == "max_rounds":
        # No retrigger invitation. Exhausting the round budget is deterministic —
        # same files, same caps, same budget — so the old "retrigger for another
        # pass" produced 21 jobs on phanthymotus-driver PR #174, three of them on
        # one SHA, each reproducing the same cut-short review.
        note = (
            f"\n> :warning: **This review was cut short** after {rounds} rounds "
            "(round limit) and may not cover the whole change — what follows is "
            "what it did reach. Re-triggering runs the same budget over the same "
            "files, so it will not get further on its own; for a change this "
            "large, splitting the PR is what helps.\n"
        )
    elif reason == "timeout":
        note = (
            f"\n> :warning: **This review was cut short** by the time limit "
            f"after {rounds} rounds. It may be incomplete.\n"
        )
    elif reason == "error":
        note = (
            f"\n> :warning: **This review ended on an error** after {rounds} "
            "rounds, so it may be incomplete.\n"
        )
    return note + (
        f"\n<sub>Explored the checkout over {rounds} rounds, "
        f"{tools} tool calls.</sub>\n"
    )


def format_no_changes(head_sha: str) -> str:
    return f"""{BOT_MARKER}
## PR Review Agent

Commit `{head_sha[:7]}` has no file changes relative to main — nothing to
build or review.
"""


def format_interrupted(head_sha: str, was_running: bool) -> str:
    """The agent shut down before this job finished.

    Restarts are operational events the author cannot infer from a comment
    frozen at "Building...", so say plainly what happened and what to do.
    """
    what = "was interrupted mid-run" if was_running else "never started"
    return f"""{BOT_MARKER}
## PR Review Agent — Interrupted

Review of `{head_sha[:7]}` {what} because the agent was stopped or restarted.
It is queued again and will run from the start when the agent is back — no need
to retrigger.
"""


def format_superseded(old_sha: str, new_sha: str) -> str:
    """A queued job dropped because a newer request arrived for the same PR."""
    return f"""{BOT_MARKER}
## PR Review Agent — Superseded

Queued review of `{old_sha[:7]}` was dropped because a newer request arrived
for `{new_sha[:7]}`. See the newer comment for status.
"""


def format_skipped_in_flight(head_sha: str) -> str:
    """A repeat trigger arrived for a commit that is already being reviewed."""
    return f"""{BOT_MARKER}
## PR Review Agent — Already in progress

A review of `{head_sha[:7]}` is already running. This request was skipped rather
than starting a second build of the same commit.

Push a new commit to review the change, or use
`/request_bot_review force` to re-run this one.
"""


def format_skipped_not_open(merged: bool) -> str:
    """A trigger on a PR that is closed or already merged."""
    state = "已合并" if merged else "已关闭"
    return f"""{BOT_MARKER}
## PR Review Agent — 未执行

这个 PR {state}，不再构建或评审。需要的话请在新的 PR 上触发。
"""


def format_skipped_already_reviewed(
    head_sha: str, status: str, finished_at: float | None
) -> str:
    """A repeat trigger arrived for a commit that was already reviewed."""
    when = ""
    if finished_at:
        from datetime import datetime, timezone
        ts = datetime.fromtimestamp(finished_at, tz=timezone.utc)
        when = f" on {ts.strftime('%Y-%m-%d %H:%M')} UTC"

    return f"""{BOT_MARKER}
## PR Review Agent — Already built

`{head_sha[:7]}` was already built{when} (result: `{status}`). This request was
skipped rather than rebuilding an unchanged commit.

- Want the tests and the code review? Comment `/request_bot_review review` — it
  always runs, no `force` needed.
- Need a fresh build of this same commit? Use `/request_bot_review force`.
"""


def format_retrying(
    head_sha: str,
    attempt: int,
    max_attempts: int,
    reason: str,
    backoff_seconds: int,
) -> str:
    """Shown between attempts when a job failed for a retryable reason."""
    return f"""{BOT_MARKER}
## PR Review Agent — Retrying

| | |
|---|---|
| Commit | `{head_sha[:7]}` |
| Attempt | {attempt} of {max_attempts} failed |
| Status | Retrying in {backoff_seconds}s... |

<details><summary>Failure reason</summary>

```
{reason}
```

</details>
"""


def format_final_failure(
    head_sha: str,
    max_attempts: int,
    attempt_errors: list[str],
) -> str:
    """All attempts exhausted — a real failure the author needs to see."""
    body = f"""{BOT_MARKER}
## PR Review Agent — Failed

Commit `{head_sha[:7]}` did not complete after {max_attempts} attempts.

Likely causes: build environment problem, network failure, unreachable
registry, or a build that exceeds the per-job time limit.
"""

    for i, err in enumerate(attempt_errors, start=1):
        body += f"""
<details><summary>Attempt {i} failure reason</summary>

```
{err}
```

</details>
"""

    body += "\nOnce resolved, comment `/request_bot_review` again to retrigger.\n"
    return body


def format_error(head_sha: str, error: str) -> str:
    """A terminal, non-retryable error (e.g. merge conflict)."""
    return f"""{BOT_MARKER}
## PR Review Agent — Error

Commit: `{head_sha[:7]}`

```
{error}
```

Push a fix and comment `/request_bot_review` again to retrigger.
"""


def format_help_message() -> str:
    """Help message explaining how to use the bot review command."""
    return f"""{BOT_MARKER}
## PR Review Agent — Usage

### Basic Usage
```
/request_bot_review
```
Builds the current PR head commit and posts the image references. It does not
run the tests or the code review — ask for those with `review`:
```
/request_bot_review review
```

### Options

- **`help`** — Show this help message
  ```
  /request_bot_review help
  ```

- **`force`** — Rebuild a commit that was already built. Not needed with
  `review`: asking for a review always runs one.
  ```
  /request_bot_review force
  ```

- **`review`** — Also run the test suites and the code review (slow: several
  minutes per PR). Runs even if this commit was reviewed before — no `force`
  needed. Combine with anything below, e.g. `review jp61`.
  ```
  /request_bot_review review
  ```

- **`skip-build`** — Skip the build step, only run the review (requires cached build)
  ```
  /request_bot_review skip-build
  ```

- **`build-only`** — Only build (the default; kept for old habits)
  ```
  /request_bot_review build-only
  ```

- **`skip-tests`** — With `review`, skip the test suites (agent-core,
  perception, actucore and the driver's own tests) that otherwise run in the
  images this job builds and are fed to the reviewer as context.
  ```
  /request_bot_review skip-tests
  ```

- **Target Selection** — Build specific components
  ```
  /request_bot_review core           # Build core only
  /request_bot_review perception     # Build perception only
  /request_bot_review actucore       # Build actucore only
  /request_bot_review unitree/g1     # Build specific driver
  ```

- **Platform Variants** — Build perception or actucore for specific JetPack
  versions or DRIVE OS (`dos7`). A version on its own means perception; next to `actucore` it
  applies to actucore alone.
  ```
  /request_bot_review jp511            # perception, JetPack 5.11
  /request_bot_review jp61             # perception, JetPack 6.1
  /request_bot_review jp71             # perception, JetPack 7.1 (Thor)
  /request_bot_review jp511 jp61       # Both versions
  /request_bot_review actucore jp61    # actucore only, JetPack 6.1
  /request_bot_review actucore jp71    # actucore only, JetPack 7.1 (Thor)
  /request_bot_review dos7             # perception, DRIVE OS 7 (AgiBot A3 ADU)
  /request_bot_review jp61 dos7        # perception on JetPack 6.1 and DRIVE OS 7
  /request_bot_review actucore dos7    # actucore only, DRIVE OS 7
  ```

### Combining Options
```
/request_bot_review force perception jp61
/request_bot_review core unitree/g1
```

### Notes
- Only one job runs at a time per commit. A repeated bare trigger on an already-built commit is skipped unless `force` is specified; `review` always runs.
- Build artifacts are cached, so `skip-build` works only after a successful build.
- Reviews typically take 15-25 minutes depending on the PR size and build targets.
"""
