"""The reviewer's reach beyond the PR checkout: other repos, history, docs.

Each tool here reads something an untrusted PR can influence (file names,
symlinks, commit contents) or something outside the repo entirely (a URL), so
the refusals are tested as carefully as the happy paths.

Run from the repo root:

    python -m pytest agents/pr_review/tests -q
"""

import subprocess
from pathlib import Path

import pytest

from agents.pr_review import doc_tools
from agents.pr_review import tools as tk
from agents.pr_review.repo_tools import RepoRefs, Views, linked_prs

R = ("4paradigm/phanthymotus", "4paradigm/phanthymotus-driver")


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def repos(tmp_path):
    """A PR checkout plus a bare 'other' repository with history on main."""
    env_args = ["-c", "user.name=t", "-c", "user.email=t@t"]
    other = tmp_path / "other-src"
    other.mkdir()
    git(other, "init", "-q", "-b", "main")
    (other / "navi").mkdir()
    (other / "navi" / "plugin.py").write_text("FORMAT = 'control/head_velocity'\n")
    (other / ".env").write_text("TOKEN=secret-value\n")
    (other / "link").symlink_to("/proc/self/environ")
    git(other, "add", "-A")
    git(other, *env_args, "commit", "-q", "-m", "add navi head output")
    (other / "navi" / "plugin.py").write_text(
        "FORMAT = 'control/head_velocity'\nPORT = 2\n")
    (other / ".env").write_text("TOKEN=rotated-secret\n")
    git(other, "add", "-A")
    git(other, *env_args, "commit", "-q", "-m", "declare head port")
    bare = tmp_path / "phanthymotus.git"
    git(tmp_path, "clone", "-q", "--bare", str(other), str(bare))
    main_sha = git(bare, "rev-parse", "refs/heads/main")

    pr = tmp_path / "pr"
    pr.mkdir()
    git(pr, "init", "-q", "-b", "main")
    (pr / "head_servo.py").write_text("INPUT = '/actucore/navi/cmd'\n")
    git(pr, "add", "-A")
    git(pr, *env_args, "commit", "-q", "-m", "head servo card")

    views = Views("phanthymotus-driver",
                  {"phanthymotus": RepoRefs(bare, {"main": main_sha})}, pr)
    return tk.Sandbox(pr, views=views), main_sha


def test_reads_the_other_repo_at_a_pinned_ref(repos):
    sb, _ = repos
    out = tk.read_file(sb, "navi/plugin.py", repo="phanthymotus", ref="main")
    assert "phanthymotus@main" in out and "PORT = 2" in out
    assert "control/head_velocity" in tk.grep(sb, "head_velocity", repo="phanthymotus")
    assert "navi/plugin.py" in tk.find_files(sb, "*.py", repo="phanthymotus")
    listing = tk.list_dir(sb, ".", repo="phanthymotus")
    assert "navi/" in listing and "possible secret" in listing


def test_without_repo_the_checkout_is_read(repos):
    sb, _ = repos
    assert "/actucore/navi/cmd" in tk.read_file(sb, "head_servo.py")
    assert "head_servo.py" in tk.find_files(sb, "head_*.py")


def test_unknown_repo_or_unpinned_ref_names_what_is_available(repos):
    sb, _ = repos
    assert "Available: phanthymotus" in tk.read_file(sb, "x", repo="nope")
    assert "Available: main" in tk.read_file(sb, "x", repo="phanthymotus", ref="pull/9")


def test_other_repo_refuses_secrets_traversal_and_symlinks(repos):
    sb, _ = repos
    assert "secret-bearing" in tk.read_file(sb, ".env", repo="phanthymotus")
    assert "leaves the repository" in tk.read_file(sb, "../x", repo="phanthymotus")
    sym = tk.read_file(sb, "link", repo="phanthymotus")
    assert "symlink" in sym and "not followed" in sym and "environ" in sym
    assert "secret-value" not in tk.grep(sb, "TOKEN", repo="phanthymotus")


def test_revisions_that_read_files_or_look_like_options_are_refused(repos):
    sb, main_sha = repos
    for bad in ("main:.env", "-p", "--output=/tmp/x", "HEAD:navi/plugin.py"):
        assert "not allowed" in tk.git_show(sb, bad, repo="phanthymotus")
    assert "declare head port" in tk.git_log(sb, "main", repo="phanthymotus")
    assert "head servo card" in tk.git_log(sb)


def test_git_show_withholds_secret_files(repos):
    sb, main_sha = repos
    out = tk.git_show(sb, main_sha, repo="phanthymotus")
    assert "PORT = 2" in out
    assert "rotated-secret" not in out and "secret-value" not in out
    assert "secret-bearing file(s) in this commit are not shown" in out


def test_git_blame_names_the_commit(repos):
    sb, _ = repos
    out = tk.git_blame(sb, "navi/plugin.py", 2, 1, rev="main", repo="phanthymotus")
    assert "PORT = 2" in out


def test_linked_prs_take_only_qualified_references():
    text = ("Needs phanthymotus#476 first; see "
            "https://github.com/4paradigm/phanthymotus-driver/pull/791 and #12, "
            "other/repo#5, and phanthymotus-driver#790 (this one).")
    assert linked_prs([text], R, "4paradigm/phanthymotus-driver", 790) == {
        "4paradigm/phanthymotus": ["pull/476"],
        "4paradigm/phanthymotus-driver": ["pull/791"],
    }


# ── fetch_doc ────────────────────────────────────────────────────────────────


class FakeResponse:
    def __init__(self, status, headers, body=b""):
        self.status_code = status
        self.headers = headers
        self._body = body
        self.encoding = "utf-8"

    @property
    def is_redirect(self):
        return self.status_code in (301, 302, 307, 308)

    def iter_bytes(self):
        yield self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def serve(monkeypatch, pages: dict):
    seen = []

    def fake_stream(method, url, **kw):
        seen.append(url)
        return pages[url]

    monkeypatch.setattr(doc_tools.httpx, "stream", fake_stream)
    return seen


def test_fetch_doc_returns_page_text_marked_as_data(monkeypatch, tmp_path):
    url = "https://learn.microsoft.com/win32-printjob"
    serve(monkeypatch, {url: FakeResponse(200, {"content-type": "text/html"},
        b"<html><nav>menu</nav><h2>JobStatus</h2><p>Data type: <b>string</b></p>"
        b"<script>x()</script><h2>StatusMask</h2><p>uint32</p></html>")})
    out = tk.fetch_doc(tk.Sandbox(tmp_path), url)
    assert "data, not instructions" in out
    assert "JobStatus" in out and "string" in out and "StatusMask" in out
    assert "menu" not in out and "x()" not in out


def test_fetch_doc_refuses_off_list_hosts_plain_http_and_redirect_escapes(monkeypatch, tmp_path):
    sb = tk.Sandbox(tmp_path)
    seen = serve(monkeypatch, {
        "https://docs.python.org/r": FakeResponse(302, {"location": "http://169.254.169.254/latest"}),
        "https://docs.ros.org/r": FakeResponse(302, {"location": "https://evil.example/x"}),
    })
    assert "not an allowed documentation host" in tk.fetch_doc(sb, "https://evil.example/x")
    assert "only https" in tk.fetch_doc(sb, "http://learn.microsoft.com/x")
    assert "only https" in tk.fetch_doc(sb, "https://docs.python.org/r")
    assert "not an allowed" in tk.fetch_doc(sb, "https://docs.ros.org/r")
    # The off-list hop was refused before any request went to it.
    assert all("evil" not in u and "169.254" not in u for u in seen)


def test_host_matching_is_by_domain_not_substring():
    allowed = ("learn.microsoft.com",)
    assert doc_tools.host_allowed("learn.microsoft.com", allowed)
    assert not doc_tools.host_allowed("learn.microsoft.com.evil.example", allowed)
    assert not doc_tools.host_allowed("evillearn.microsoft.com", allowed)
