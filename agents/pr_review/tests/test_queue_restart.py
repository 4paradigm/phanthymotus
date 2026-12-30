"""A redeploy must not drop the queue.

On 12-16 a redeploy cancelled 18 queued reviews at once and every author had to
retrigger by hand; on 12-17 the backlog was 35. Queued jobs never started, so
they are kept on stop and run again on the next start.

Run from the repo root:

    python -m pytest agents/pr_review/tests -q
"""

import asyncio

from agents.pr_review.job_queue import JobQueue
from agents.pr_review.models import JobStatus, ReviewJob
from agents.pr_review.review_agent import is_refusal
from agents.pr_review.store import JobStore


def job(n, status=JobStatus.QUEUED, **kw):
    j = ReviewJob(repo_full_name="4paradigm/phanthymotus-driver", pr_number=n,
                  pr_head_sha=f"{n:040d}", pr_head_ref="b", pr_base_ref="main",
                  comment_id=1, requester="u", force_targets=["core"], **kw)
    j.status = status
    return j


class GH:
    async def edit_comment(self, *a):
        pass


def test_queued_jobs_survive_stop_and_are_restored(tmp_path):
    async def go():
        store = JobStore(str(tmp_path))
        store.init()
        q = JobQueue(max_workers=0, config=None, github_client=GH(),
                     workspace_mgr=None, store=store)
        waiting = [job(1, pr_title="first"), job(2)]
        running = job(3, status=JobStatus.RUNNING)
        for j in waiting + [running]:
            q._jobs.append(j)
            await store.save_job(j)
        reviewing = job(4, status=JobStatus.BUILD_SUCCESS)
        q._jobs.append(reviewing)
        await store.save_job(reviewing)
        await q.stop()
        assert all(j.status == JobStatus.QUEUED for j in waiting)

        # Next process: everything that had not finished runs again —
        # including a job in its review stage (build_success).
        await store.reconcile_orphans()
        restored = await store.queued_jobs()
        assert [j.pr_number for j in restored] == [1, 2, 3, 4]
        assert restored[0].pr_title == "first"
        assert restored[0].force_targets == ["core"]
        assert restored[0].id == waiting[0].id

        q2 = JobQueue(max_workers=0, config=None, github_client=GH(),
                      workspace_mgr=None, store=store)
        assert await q2.restore(restored) == 4
        assert q2.queue_size() == 4
    asyncio.run(go())


def test_claude_code_only_rejection_takes_the_fallback():
    assert is_refusal('HTTP 400: {"error":{"message":"This service only accepts '
                      'requests from Claude Code. Please use Claude Code. '
                      '本服务仅支持 Claude Code 客户端，请使用 Claude Code 访问。"}}')


def test_builds_and_tests_have_separate_slots():
    from agents.pr_review import worker
    from agents.pr_review.config import Config
    worker._build_slots = worker._test_slots = None
    cfg = Config(max_concurrent_builds=1, max_concurrent_tests=3)
    assert worker._build_slot(cfg)._value == 1
    assert worker._test_slot(cfg)._value == 3
    assert worker._build_slot(cfg) is not worker._test_slot(cfg)
    worker._build_slots = worker._test_slots = None


def test_identical_tree_builds_are_found_for_reuse(tmp_path):
    from agents.pr_review.models import BuildResult, BuildTarget
    async def go():
        store = JobStore(str(tmp_path))
        store.init()
        first = job(9)
        await store.save_job(first)
        await store.save_build_result(first.id, 0, BuildResult(
            target=BuildTarget.DRIVER, driver_path="unitree/g1", success=True,
            image_tag="reg/g1:1", log_tail="", source_tree="t" * 40))
        await store.save_build_result(first.id, 1, BuildResult(
            target=BuildTarget.CORE, driver_path=None, success=False,
            image_tag="", log_tail="", source_tree="t" * 40))
        found = await store.reusable_builds(first.repo_full_name, 9, "t" * 40)
        assert [(b.target, b.image_tag, b.reused_from) for b in found] == [
            (BuildTarget.DRIVER, "reg/g1:1", first.id)]
        assert await store.reusable_builds(first.repo_full_name, 9, "u" * 40) == []
        assert await store.reusable_builds(first.repo_full_name, 10, "t" * 40) == []
    asyncio.run(go())


def test_reuse_skips_the_build_and_keeps_the_image(tmp_path, monkeypatch):
    from agents.pr_review import worker
    from agents.pr_review.config import Config
    from agents.pr_review.models import BuildResult, BuildTarget
    built = []

    async def fake_build(worktree, path, config, log_path):
        built.append(path)
        return BuildResult(target=BuildTarget.DRIVER, driver_path=path,
                           success=True, image_tag="reg/new", log_tail="")
    monkeypatch.setattr(worker, "build_driver", fake_build)

    async def go():
        store = JobStore(str(tmp_path))
        store.init()
        j = job(11)
        prior = BuildResult(target=BuildTarget.DRIVER, driver_path="a/b", success=True,
                            image_tag="reg/old", log_tail="", source_tree="t", reused_from="j0")
        plan = [(BuildTarget.DRIVER, "a/b", ""), (BuildTarget.DRIVER, "c/d", "")]
        res = await worker._execute_builds(
            j, plan, tmp_path, Config(), store, source_tree="t",
            reusable={(BuildTarget.DRIVER, "a/b", ""): prior})
        assert built == ["c/d"]
        assert res[0].image_tag == "reg/old" and "Reused" in res[0].log_tail
        assert res[1].image_tag == "reg/new" and res[1].source_tree == "t"
    asyncio.run(go())


def test_merge_backfill_does_not_block_polling(tmp_path):
    from agents.pr_review.config import Config
    from agents.pr_review.poller import Poller
    calls = []

    class SlowGH:
        async def list_repo_comments(self, repo, since, page, per_page):
            calls.append(("poll", repo))
            return []

    async def go():
        cfg = Config(data_dir=str(tmp_path), repo_names=("o/a",), poll_interval_seconds=1)
        p = Poller(cfg, SlowGH(), job_queue=None, store=None)

        async def slow_backfill(repo):
            await asyncio.sleep(30)          # the 70-100 s closed-PR listing
        p._backfill_merge_commits = slow_backfill
        await p.start()
        await asyncio.sleep(2.5)
        polled = p.poll_count
        await p.stop()
        assert polled >= 2, polled
    asyncio.run(go())
