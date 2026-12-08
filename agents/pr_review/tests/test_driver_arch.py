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


def test_unsupported_driver_arch_fails_before_build(tmp_path, monkeypatch):
    build = AsyncMock()
    monkeypatch.setattr(builder, "_build_with_script", build)
    result = asyncio.run(builder.build_driver(
        tmp_path, "unitree/g1", SimpleNamespace(image_namespace_drivers="test", mirror="none"),
        tmp_path / "build.log", "amd64"))
    assert result.success is False
    assert "Unsupported" in result.log_tail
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


def test_arm64_builder_invocation_is_unchanged(tmp_path, monkeypatch):
    from agents.pr_review.models import BuildResult
    build = AsyncMock(return_value=BuildResult(
        BuildTarget.DRIVER, "agilex/piper", True, "legacy-arm64-ref", ""
    ))
    monkeypatch.setattr(builder, "_build_with_script", build)
    monkeypatch.setattr(builder, "_verify_registry_digest", AsyncMock())
    config = SimpleNamespace(image_namespace_drivers="drivers", mirror="none")
    result = asyncio.run(builder.build_driver(
        tmp_path, "agilex/piper", config, tmp_path / "arm64.log"
    ))
    assert result.success
    assert build.call_args.kwargs["args"] == ["--mirror", "none", "agilex/piper"]
    assert build.call_args.kwargs["variant"] == ""
    builder._verify_registry_digest.assert_not_called()


def test_amd64_image_reference_requires_exact_repo_and_commit():
    config = SimpleNamespace(
        registry="registry.invalid", image_namespace_drivers="drivers"
    )
    ref = "registry.invalid/drivers/agilex/piper:release.261208.abcdef0-amd64"
    assert builder._valid_amd64_image_ref(ref, config, "abcdef0")
    assert not builder._valid_amd64_image_ref(
        ref.replace("/drivers/", "/other/"), config, "abcdef0"
    )
    assert not builder._valid_amd64_image_ref(ref, config, "1234567")
    assert not builder._valid_amd64_image_ref(ref.replace("-amd64", ""), config, "abcdef0")

def test_builder_passes_arch_and_verifies_registry(tmp_path, monkeypatch):
    (tmp_path / "build.sh").write_text("case \"$1\" in --arch) ;; esac\n", encoding="utf-8")
    from agents.pr_review.models import BuildResult
    digest = "sha256:" + "b" * 64
    ref = "registry.invalid/drivers/agilex/piper:release.261208.abcdef0-amd64"
    build = AsyncMock(return_value=BuildResult(
        BuildTarget.DRIVER, "agilex/piper", True, ref,
        "Verified registry digest: " + digest, variant="amd64"
    ))
    verify = AsyncMock(return_value=(digest, ""))
    monkeypatch.setattr(builder, "_git_short_sha", lambda _: "abcdef0")
    monkeypatch.setattr(builder, "_verify_registry_digest", verify)
    monkeypatch.setattr(builder, "_build_with_script", build)
    config = SimpleNamespace(
        image_namespace_drivers="drivers", mirror="none", push_enabled=True,
        registry="registry.invalid"
    )
    result = asyncio.run(builder.build_driver(
        tmp_path, "agilex/piper", config, tmp_path / "build.log", "amd64"))
    assert result.success and result.registry_digest == digest
    assert build.call_args.kwargs["args"] == ["--mirror", "none", "--arch", "amd64", "agilex/piper"]
    assert build.call_args.kwargs["variant"] == "amd64"
    verify.assert_awaited_once_with(ref, config)


def test_builder_rejects_registry_digest_mismatch(tmp_path, monkeypatch):
    (tmp_path / "build.sh").write_text("case \"$1\" in --arch) ;; esac\n", encoding="utf-8")
    from agents.pr_review.models import BuildResult
    claimed = "sha256:" + "a" * 64
    actual = "sha256:" + "b" * 64
    ref = "registry.invalid/drivers/agilex/piper:release.261208.abcdef0-amd64"
    build = AsyncMock(return_value=BuildResult(
        BuildTarget.DRIVER, "agilex/piper", True, ref,
        "Verified registry digest: " + claimed, variant="amd64"
    ))
    monkeypatch.setattr(builder, "_git_short_sha", lambda _: "abcdef0")
    monkeypatch.setattr(builder, "_verify_registry_digest", AsyncMock(return_value=(actual, "")))
    monkeypatch.setattr(builder, "_build_with_script", build)
    config = SimpleNamespace(
        image_namespace_drivers="drivers", mirror="none", push_enabled=True,
        registry="registry.invalid"
    )
    result = asyncio.run(builder.build_driver(
        tmp_path, "agilex/piper", config, tmp_path / "build.log", "amd64"))
    assert result.success is False and result.image_tag == ""
    assert "does not match" in result.log_tail

def test_tag_and_comment(tmp_path):
    from agents.pr_review.comments import format_build_result
    from agents.pr_review.models import BuildResult
    ref = "registry.invalid/drivers/agilex/piper:release.261208.abcdef0-amd64"
    forged_digest = "sha256:" + "a" * 64
    verified_digest = "sha256:" + "b" * 64
    log = tmp_path / "log"
    log.write_text(ref, encoding="utf-8")
    assert builder._extract_image_tag(log) == ref
    result = BuildResult(BuildTarget.DRIVER, "agilex/piper", True, ref,
                         "Verified registry digest: " + forged_digest,
                         container_name="piper", variant="amd64")
    comment = format_build_result("a"*40, [result], build_ref_sha="b"*40)
    assert "a"*40 in comment and "b"*40 in comment and ref in comment
    assert "linux/amd64" in comment
    assert forged_digest not in comment and "local build" in comment
    assert "docker pull" not in comment
    result.registry_digest = verified_digest
    verified = format_build_result("a"*40, [result], build_ref_sha="b"*40)
    assert verified_digest in verified and forged_digest not in verified
    assert f"docker pull {ref.rsplit(':', 1)[0]}@{verified_digest}" in verified
    assert "run-pr-image.sh | bash" not in verified


def test_amd64_declared_target_without_completion_is_rejected(tmp_path, monkeypatch):
    from agents.pr_review.config import Config
    ref = "registry.invalid/drivers/agilex/piper:release.261208.abcdef0-amd64"
    script = tmp_path / "build.sh"
    script.write_text("#!/bin/bash\n", encoding="utf-8")
    async def fake_run(cmd, cwd, env, timeout, idle_timeout, log_path, label):
        log_path.write_text(f"构建 PiPER → {ref}\nVerified registry digest: {'a' * 64}\n", encoding="utf-8")
        return True, "", 0
    monkeypatch.setattr(builder, "_run_build", fake_run)
    result = asyncio.run(builder._build_with_script(
        BuildTarget.DRIVER, "agilex/piper", script, [], tmp_path, Config(),
        tmp_path / "incomplete.log", variant="amd64"
    ))
    assert result.success is False and result.image_tag == ""


def test_registry_inspection_returns_digest_and_platform(monkeypatch):
    import json
    digest = "sha256:" + "c" * 64
    manifest = {"schemaVersion": 2, "mediaType": "application/vnd.docker.distribution.manifest.v2+json", "digest": digest}
    image = {"os": "linux", "architecture": "amd64"}
    processes = [
        SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(json.dumps(manifest).encode(), b""))),
        SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(json.dumps(image).encode(), b""))),
    ]
    spawn = AsyncMock(side_effect=processes)
    monkeypatch.setattr(builder.asyncio, "create_subprocess_exec", spawn)
    config = SimpleNamespace(
        registry="registry.invalid", registry_user="user", registry_password="pass",
        image_namespace="drivers", image_namespace_drivers="drivers", mirror="none",
        resource_center_url="", resource_center_api_key=""
    )
    actual, error = asyncio.run(builder._verify_registry_digest(
        "registry.invalid/drivers/agilex/piper:release.261208.abcdef0-amd64", config
    ))
    assert actual == digest and not error
    assert spawn.await_count == 2


def test_registry_inspection_rejects_wrong_platform(monkeypatch):
    import json
    digest = "sha256:" + "d" * 64
    manifest = {"schemaVersion": 2, "mediaType": "application/vnd.docker.distribution.manifest.v2+json", "digest": digest}
    image = {"os": "linux", "architecture": "arm64"}
    processes = [
        SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(json.dumps(manifest).encode(), b""))),
        SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(json.dumps(image).encode(), b""))),
    ]
    monkeypatch.setattr(builder.asyncio, "create_subprocess_exec", AsyncMock(side_effect=processes))
    config = SimpleNamespace(
        registry="registry.invalid", registry_user="user", registry_password="pass",
        image_namespace="drivers", image_namespace_drivers="drivers", mirror="none",
        resource_center_url="", resource_center_api_key=""
    )
    actual, error = asyncio.run(builder._verify_registry_digest("image:tag", config))
    assert not actual and "linux/amd64" in error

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


def test_old_driver_rejected_before_any_build(tmp_path, monkeypatch):
    (tmp_path / "build.sh").write_text("exit 0\n", encoding="utf-8")
    build = AsyncMock()
    monkeypatch.setattr(builder, "_build_with_script", build)
    result = asyncio.run(builder.build_driver(
        tmp_path, "agilex/piper", SimpleNamespace(image_namespace_drivers="drivers", mirror="none"),
        tmp_path / "old-driver.log", "amd64",
    ))
    assert not result.success and "upgrade the Driver first" in result.log_tail
    build.assert_not_called()
