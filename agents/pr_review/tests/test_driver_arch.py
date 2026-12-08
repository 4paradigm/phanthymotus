"""CPU architecture requests must never silently build the ARM64 default."""
import asyncio
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.pr_review import builder, trigger
from agents.pr_review.models import BuildTarget, ReviewJob, parse_trigger_command
from agents.pr_review.worker import _build_plan
from agents.pr_review.store import JobStore
from agents.pr_review.job_queue import JobQueue
from agents.pr_review.models import JobStatus


@pytest.mark.parametrize("token,arch", [("", "arm64"), ("arm64", "arm64"),
                                       ("amd64", "amd64"), ("arch=amd64", "amd64")])
def test_parse(token, arch):
    parsed = parse_trigger_command(f"/request_bot_review agilex/piper {token} force build-only")
    assert not parsed["error"]
    assert parsed["cpu_arch"] == arch
    assert parsed["force"] and parsed["build_only"]


@pytest.mark.parametrize("command", ["agilex/piper riscv64", "agilex/piper arch=riscv64",
                                    "agilex/piper amd64 arm64", "unitree/g1 amd64",
                                    "agilex/piper amd64 skip-build", "agilex/piper amd64 jp61",
                                    "agilex/piper amd64 jp99", "agilex/piper amd64 amd64"])
def test_reject(command):
    assert parse_trigger_command("/request_bot_review " + command)["error"]


def job(arch="arm64"):
    return ReviewJob(repo_full_name="4paradigm/phanthymotus-driver", pr_number=1,
                     pr_head_sha="a"*40, pr_head_ref="feature", pr_base_ref="main",
                     comment_id=1, requester="dev", force_targets=["agilex/piper"],
                     cpu_arch=arch)


def test_build_plan_keeps_arch():
    assert _build_plan(job("amd64"), [BuildTarget.DRIVER], ["agilex/piper"]) == [
        (BuildTarget.DRIVER, "agilex/piper", "amd64")]
    assert _build_plan(job(), [BuildTarget.DRIVER], ["agilex/piper"]) == [
        (BuildTarget.DRIVER, "agilex/piper", "")]


def test_driver_log_name():
    assert builder.log_filename(0, BuildTarget.DRIVER, "agilex/piper", "amd64") == "0-agilex-piper-amd64.log"


def test_request_identity():
    assert job().request_key != job("amd64").request_key

def test_queue_and_persistence(tmp_path):
    async def scenario():
        store = JobStore(str(tmp_path))
        store.init()
        queue = JobQueue(0, None, None, None, store)
        arm, amd = job(), job("amd64")
        await queue.enqueue(arm)
        await queue.enqueue(amd)
        assert arm.status == amd.status == JobStatus.QUEUED
        assert queue.has_pending_job(arm.repo_full_name, 1, arm.pr_head_sha, arm.request_key)
        assert queue.has_pending_job(amd.repo_full_name, 1, amd.pr_head_sha, amd.request_key)
        prior = await store.find_jobs_for_commit(amd.repo_full_name, 1, amd.pr_head_sha)
        assert {j["options"]["cpu_arch"] for j in prior} == {"arm64", "amd64"}
        await queue.enqueue(job("amd64"))
        assert amd.status == JobStatus.CANCELLED
        assert arm.status == JobStatus.QUEUED
    asyncio.run(scenario())


def test_old_database_defaults_to_arm64(tmp_path):
    store = JobStore(str(tmp_path))
    store.init()
    arm = job()
    asyncio.run(store.save_job(arm))
    with sqlite3.connect(tmp_path / "jobs.db") as conn:
        conn.execute("ALTER TABLE jobs DROP COLUMN cpu_arch")
    store.init()
    row = asyncio.run(store.get_job(arm.id))
    assert row["options"]["cpu_arch"] == "arm64"


def test_old_driver_fails_without_build(tmp_path, monkeypatch):
    script = tmp_path / "build.sh"
    script.write_text("#!/bin/bash\\nexit 0\\n", encoding="utf-8")
    build = AsyncMock()
    monkeypatch.setattr(builder, "_build_with_script", build)
    result = asyncio.run(builder.build_driver(
        tmp_path, "agilex/piper", SimpleNamespace(image_namespace_drivers="test", mirror="none", push_enabled=True),
        tmp_path / "build.log", "amd64"))
    assert result.success is False
    assert "upgrade" in result.log_tail
    build.assert_not_called()


def test_persisted_dedup_distinguishes_arch(tmp_path):
    async def scenario():
        store = JobStore(str(tmp_path))
        store.init()
        arm, amd = job(), job("amd64")
        arm.status = JobStatus.REVIEW_DONE
        await store.save_job(arm)
        queue = JobQueue(0, None, None, None, store)
        args = (arm.repo_full_name, 1, arm.pr_head_sha, queue, store)
        assert await trigger._should_skip(*args, arm.request_key)
        assert await trigger._should_skip(*args, amd.request_key) is None
    asyncio.run(scenario())

def test_request_modes_distinct():
    a, b = job(), job()
    b.build_only = True
    assert a.request_key != b.request_key


def test_builder_positive_handshake(tmp_path, monkeypatch):
    script = tmp_path / "build.sh"
    script.write_text('echo "driver-build-arch-v1"\n', encoding="utf-8")
    process = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"driver-build-arch-v1\n", b"")))
    spawn = AsyncMock(return_value=process)
    build = AsyncMock(return_value=SimpleNamespace(success=True))
    monkeypatch.setattr(builder.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(builder, "_build_with_script", build)
    result = asyncio.run(builder.build_driver(
        tmp_path, "agilex/piper", SimpleNamespace(image_namespace_drivers="test", mirror="none", push_enabled=True),
        tmp_path / "build.log", "amd64"))
    assert result.success
    assert spawn.call_args.args[-1] == "--arch-protocol-version"
    assert build.call_args.kwargs["args"] == ["--mirror", "none", "--arch", "amd64", "agilex/piper"]
    assert build.call_args.kwargs["variant"] == "amd64"


def test_tag_and_comment(tmp_path):
    from agents.pr_review.comments import format_build_result
    from agents.pr_review.models import BuildResult
    ref = "registry.invalid/drivers/agilex/piper:release.261208.abcdef0-amd64"
    log = tmp_path / "log"
    log.write_text(ref, encoding="utf-8")
    assert builder._extract_image_tag(log) == ref
    result = BuildResult(BuildTarget.DRIVER, "agilex/piper", True, ref, "Verified registry digest: sha256:" + "a"*64,
                         container_name="piper", variant="amd64")
    comment = format_build_result("a"*40, [result], build_ref_sha="b"*40)
    assert "a"*40 in comment and "b"*40 in comment and ref in comment
    assert "linux/amd64" in comment and "docker pull" in comment
    assert "run-pr-image.sh | bash" not in comment
    assert "sha256:" + "a"*64 in comment
    result.log_tail = ""
    local = format_build_result("a"*40, [result])
    assert "docker pull" not in local and "local build" in local

@pytest.mark.parametrize("arch", ["arm64", "amd64"])
def test_explicit_arch_rejects_wrong_repo(arch):
    from agents.pr_review.config import Config
    client = SimpleNamespace(post_comment=AsyncMock(), get_pr=AsyncMock())
    queue = SimpleNamespace(enqueue=AsyncMock())
    result = asyncio.run(trigger.create_job_from_comment(
        "4paradigm/phanthymotus", 1, 1,
        f"/request_bot_review agilex/piper {arch}", "dev",
        Config(), client, queue, None))
    assert result is None
    client.get_pr.assert_not_called()
    queue.enqueue.assert_not_called()
