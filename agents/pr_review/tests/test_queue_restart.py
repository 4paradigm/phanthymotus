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
