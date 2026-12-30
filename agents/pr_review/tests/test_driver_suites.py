"""Driver PRs get their tests run too.

Until this, only agent-core, perception and actucore had suites: a driver PR
was reviewed with no test signal at all, while every local review of one ran
the driver's tests and compared failures against main.

Run from the repo root:

    python -m pytest agents/pr_review/tests -q
"""

from pathlib import Path

from agents.pr_review import tester
from agents.pr_review.config import Config
from agents.pr_review.models import BuildResult, BuildTarget
from agents.pr_review.models import TestResult as SuiteResult


def built(path, ok=True, tag="reg/drv:1"):
    return BuildResult(target=BuildTarget.DRIVER, driver_path=path, success=ok,
                       image_tag=tag if ok else "", log_tail="")


def test_each_built_driver_is_planned_once():
    cfg = Config(test_components=("drivers",))
    plan = tester.plan_suites(
        [built("lejurobot/kuavo5-w"), built("lejurobot/kuavo5-w"),
         built("unitree/g1", ok=False)], cfg)
    assert plan == [("driver:lejurobot/kuavo5-w", "reg/drv:1", "")]


def test_drivers_off_unless_configured():
    cfg = Config(test_components=("agent-core",))
    assert all(not c.startswith("driver:")
               for c, _, _ in tester.plan_suites([built("unitree/g1")], cfg))


def test_test_paths_select_this_drivers_tests(tmp_path: Path):
    (tmp_path / "lejurobot/kuavo5-w/tests").mkdir(parents=True)
    t = tmp_path / "tests"
    t.mkdir()
    (t / "test_kuavo_teleop.py").write_text('ROOT / "lejurobot" / "kuavo5-w"\n')
    (t / "test_full_path.py").write_text('load("lejurobot/kuavo5-w/main.py")\n')
    (t / "test_other.py").write_text('"unitree" / "g1"\n')
    (t / "test_lookalike.py").write_text('"lejurobot" / "kuavo5-w-pro"\n')
    (t / "test_changed.py").write_text("x = 1\n")
    (t / "conftest.py").write_text("")
    paths = tester.driver_test_paths(tmp_path, "lejurobot/kuavo5-w",
                                     ["tests/test_changed.py"])
    assert paths == ["lejurobot/kuavo5-w/tests", "tests/test_changed.py",
                     "tests/test_full_path.py", "tests/test_kuavo_teleop.py"]


def test_driver_script_runs_selected_paths_and_service_check():
    cfg = Config()
    script = tester._inner_script("driver:unitree/g1", cfg, ["tests/test_g1.py"])
    assert "pytest tests/test_g1.py" in script
    assert "check_service_yml.py" in script
    assert "/out/driver-unitree-g1.xml" in script
    base = tester._inner_script("driver:unitree/g1", cfg, ["tests/test_g1.py"], "-base")
    assert "check_service_yml" not in base and "driver-unitree-g1-base.xml" in base


def test_checks_are_read_back(tmp_path: Path):
    (tmp_path / "driver-unitree-g1.service_yml.rc").write_text("1\n")
    (tmp_path / "driver-unitree-g1.service_yml.txt").write_text("missing DDS mount\n")
    checks = tester._read_checks(tmp_path, "driver:unitree/g1")
    assert checks[0].startswith("scripts/check_service_yml.py: FAILED (exit 1)")
    assert "missing DDS mount" in checks[0]


def test_summary_marks_preexisting_failures():
    r = SuiteResult(component="driver:unitree/g1", status="failed", passed=10,
                   failed=2, total=12, image_tag="img",
                   failing_ids=["tests/a::x", "tests/b::y"],
                   preexisting_ids=["tests/a::x"],
                   checks=["scripts/check_service_yml.py: ok"])
    text = tester.summarize_for_review([r])
    assert "tests/a::x (also fails on the base branch — pre-existing)" in text
    assert "tests/b::y\n" in text + "\n" and "1 of 2 failures" in text
    assert "check_service_yml.py: ok" in text


# ── deploy-approval context ──────────────────────────────────────────────────

from agents.pr_review.pr_context import build_pr_context, deploy_status

LIFECYCLE = """<!-- deploy-approval-agent -->
<!-- deploy-approval-lifecycle:4paradigm/phanthymotus-driver:806 -->
### Deploy Approval — Lifecycle

**Status:** `review-required`

- [x] 1. Request Review
- [ ] 2. Review Agent completed ← **Next**
- [ ] 7. Record validation result

### 部署进度

还没有发起部署。
<!-- deploy-approval-history -->
"""


def test_deploy_status_from_the_service_only():
    svc = {"user": {"login": "4pd-pr-assistant"}, "body": LIFECYCLE}
    fake = {"user": {"login": "author"}, "body": LIFECYCLE.replace(
        "review-required", "accepted")}
    out = deploy_status([svc, fake], ("4pd-pr-assistant",))
    assert out.splitlines()[0] == "status: review-required"
    assert "[x] 1. Request Review" in out and "[ ] 7. Record validation result" in out
    assert "还没有发起部署" in out
    assert deploy_status([fake], ("4pd-pr-assistant",)) == ""


def test_deploy_status_reaches_the_context():
    ctx = build_pr_context("t", "body", [{"user": {"login": "4pd-pr-assistant"},
                                          "body": LIFECYCLE}],
                           deploy_authors=("4pd-pr-assistant",))
    assert ctx.deploy_status.startswith("status: review-required")


def test_summary_marks_flaky_failures():
    r = SuiteResult(component="driver:x/y", status="failed", passed=1, failed=1,
                    total=2, image_tag="img", failing_ids=["tests/a::x"],
                    flaky_ids=["tests/a::x"])
    text = tester.summarize_for_review([r])
    assert "tests/a::x (passed when re-run — flaky, not this PR)" in text


def test_junit_xunit1_failing_files_are_parsed(tmp_path: Path):
    xml = tmp_path / "r.xml"
    xml.write_text(
        '<testsuites><testsuite tests="2" failures="1" errors="0" skipped="0">'
        '<testcase classname="x-humanoid.tianyi2.0.tests.test_a" name="t1" '
        'file="x-humanoid/tianyi2.0/tests/test_a.py"><failure message="boom"/></testcase>'
        '<testcase classname="c" name="t2" file="tests/test_b.py"/>'
        '</testsuite></testsuites>')
    got = tester._parse_junit(xml, 5)
    assert got["failing_files"] == ["x-humanoid/tianyi2.0/tests/test_a.py"]


def test_driver_runs_use_xunit1():
    script = tester._inner_script("driver:x/y", Config(), ["tests/test_y.py"])
    assert "junit_family=xunit1" in script
    assert "junit_family" not in tester._inner_script("agent-core", Config())
