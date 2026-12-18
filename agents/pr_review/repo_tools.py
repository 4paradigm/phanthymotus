"""Read-only views beyond the PR checkout: other repos, other refs, git history.

The checkout tools in `tools.py` see one tree — the PR's. Two kinds of review
need more:

- **Cross-repo changes.** A driver PR adding a format that navi produces, or a
  navi PR consuming a field a driver declares, is half a change. The reviewer
  of driver #790 wrote "I could not verify it from this repo"; the reviewer of
  #476 "nothing in this repo produces `scan_interface`". Both were blind, not
  wrong.
- **History.** Why a line is there, whether a removed helper still has callers
  on main, what the PR's own commit messages say.

Everything here reads **git objects**, never a checkout: `ls-tree`, `cat-file`,
`log`, `show`, `blame` against a pinned commit in a bare clone (or the PR
worktree's own repository). Objects are immutable, so a concurrent fetch by
another job cannot change what a review is reading, and there is no second
working tree to keep in sync. A symlink is a blob holding its target path — it
is reported, never followed — so the symlink escape `tools.Sandbox` exists to
stop cannot happen here at all.

What still has to be enforced is the same as in `tools.py`: no path outside the
tree (`..`, absolute), no secret-bearing filename, and — new here — no revision
syntax that reads a file by itself (`rev:path`) or that git could take as an
option.
"""

import fnmatch
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from . import tools as tk
from .reviewer import is_sensitive_name

GIT_TIMEOUT_S = 60
MAX_LOG_COMMITS = 50
MAX_BLAME_LINES = 200
MAX_GLOB_RESULTS = 300

# A revision the model may name: refs, shas, `~`/`^` navigation and `a..b`
# ranges. Deliberately no `:` — `HEAD:.env` is a path read that would bypass the
# secret refusal — and no leading `-`, which git would parse as an option.
_REV_PART = r"[A-Za-z0-9][A-Za-z0-9._/~^@{}-]*"
_REV_RE = re.compile(rf"^{_REV_PART}(\.\.\.?{_REV_PART})?$")

# Flags on every git call: no pager, no external diff or textconv drivers (both
# can be named by a repository's .gitattributes), paths printed verbatim.
_GIT = ["git", "-c", "core.quotepath=off", "--no-pager"]
_DIFF_FLAGS = ["--no-ext-diff", "--no-textconv", "--no-color"]


@dataclass
class RepoRefs:
    """One repository the reviewer may read, and the refs pinned for it."""

    git_dir: Path
    refs: dict[str, str] = field(default_factory=dict)   # name -> commit sha


class Views:
    """Everything outside the checkout that a review may read.

    Built by the worker: `repos` maps a short repo name (`phanthymotus`) to its
    bare clone and pinned refs — always `main`, plus the PR's own head as
    `pull/<n>` and any PR it links to. `own` names the PR's repository, so
    `repo=""` means "this one".
    """

    def __init__(self, own: str, repos: dict[str, RepoRefs], worktree: Path):
        self.own = own
        self.repos = repos
        self.worktree = worktree

    def describe(self) -> str:
        """The repo/ref table for the system prompt."""
        rows = []
        for name, r in sorted(self.repos.items()):
            tag = " (this PR's repository)" if name == self.own else ""
            rows.append(f"- `{name}`{tag}: refs {', '.join(f'`{k}`' for k in r.refs)}")
        return "\n".join(rows)

    def tree(self, repo: str, ref: str) -> "GitTree | str":
        """A pinned tree, or an error string naming what is available."""
        name = (repo or self.own).strip()
        r = self.repos.get(name)
        if r is None:
            return (f"error: unknown repo {name!r}. Available: "
                    f"{', '.join(sorted(self.repos)) or 'none'}")
        ref = (ref or "main").strip()
        sha = r.refs.get(ref)
        if sha is None:
            return (f"error: ref {ref!r} is not available for {name}. Available: "
                    f"{', '.join(r.refs)}. Only refs pinned for this review can be read.")
        return GitTree(r.git_dir, sha, f"{name}@{ref}")

    def git_dir(self, repo: str) -> "Path | str":
        """Where history commands run: the PR worktree for this repo, else a bare clone."""
        name = (repo or self.own).strip()
        if name == self.own:
            return self.worktree
        r = self.repos.get(name)
        if r is None:
            return (f"error: unknown repo {name!r}. Available: "
                    f"{', '.join(sorted(self.repos)) or 'none'}")
        return r.git_dir


def _run(cwd: Path, args: list[str], data: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        _GIT + args, cwd=str(cwd), input=data, capture_output=True,
        timeout=GIT_TIMEOUT_S,
    )


def _clean_path(raw: str) -> str:
    """Repo-relative path, or raise SandboxError. Same refusals as the checkout."""
    p = (raw or "").strip().strip("/")
    parts = [x for x in p.split("/") if x not in ("", ".")]
    if any(x == ".." for x in parts):
        raise tk.SandboxError(f"{raw!r} leaves the repository and was refused.")
    if set(parts) & tk.EXCLUDED_DIRS:
        raise tk.SandboxError(f"{raw!r} is inside an excluded directory")
    if any(is_sensitive_name(x) for x in parts):
        raise tk.SandboxError(
            f"{raw!r} matches a secret-bearing filename pattern and was refused."
        )
    return "/".join(parts)


def _check_rev(rev: str) -> str:
    rev = (rev or "").strip()
    if not _REV_RE.match(rev):
        raise tk.SandboxError(
            f"revision {rev!r} is not allowed. Use a ref, a sha, `~`/`^`, or an "
            "`a..b` range — not `rev:path` and nothing starting with `-`."
        )
    return rev


class GitTree:
    """A read-only view of one commit in one repository."""

    def __init__(self, git_dir: Path, sha: str, label: str):
        self.git_dir = git_dir
        self.sha = sha
        self.label = label

    def entries(self, path: str, recursive: bool = False) -> list[tuple[str, str, str, int, str]]:
        """(mode, type, object sha, size, path) rows under `path`."""
        args = ["ls-tree", "-l", "-z"]
        if recursive:
            args.append("-r")
        args.append(self.sha)
        if path:
            args += ["--", path if recursive else path + "/"]
        out = _run(self.git_dir, args)
        if out.returncode != 0:
            raise tk.SandboxError(f"cannot list {path or '.'}: "
                                  f"{out.stderr.decode(errors='replace').strip()[:200]}")
        rows = []
        for rec in out.stdout.decode(errors="replace").split("\0"):
            if not rec:
                continue
            meta, _, name = rec.partition("\t")
            mode, typ, obj, size = meta.split()
            rows.append((mode, typ, obj, int(size) if size.isdigit() else 0, name))
        return rows

    def lookup(self, path: str) -> tuple[str, str, str, int] | None:
        """(mode, type, sha, size) of one path, or None."""
        out = _run(self.git_dir, ["ls-tree", "-l", "-z", self.sha, "--", path])
        rec = out.stdout.decode(errors="replace").split("\0")[0]
        if out.returncode != 0 or not rec:
            return None
        meta, _, _ = rec.partition("\t")
        mode, typ, obj, size = meta.split()
        return mode, typ, obj, int(size) if size.isdigit() else 0

    def blobs(self, shas: list[str]) -> dict[str, bytes]:
        """Contents of many blobs in one `cat-file --batch`."""
        if not shas:
            return {}
        out = _run(self.git_dir, ["cat-file", "--batch"],
                   data=("\n".join(shas) + "\n").encode())
        data, found, i = out.stdout, {}, 0
        while i < len(data):
            nl = data.index(b"\n", i)
            head = data[i:nl].split()
            i = nl + 1
            if len(head) < 3 or head[1] == b"missing":
                continue
            size = int(head[2])
            found[head[0].decode()] = data[i:i + size]
            i += size + 1
        return found


# ── Tree tools: list_dir / read_file / grep / glob at another repo or ref ──────


def list_tree(tree: GitTree, path: str) -> str:
    try:
        path = _clean_path(path)
        rows = tree.entries(path)
    except tk.SandboxError as e:
        return f"error: {e}"
    if not rows:
        return f"error: {path or '.'!r} is not a directory at {tree.label}"
    rows.sort(key=lambda r: (r[1] != "tree", r[4].lower()))
    out = []
    for mode, typ, _, size, name in rows[:tk.MAX_LIST_ENTRIES]:
        base = name.rsplit("/", 1)[-1]
        if base in tk.EXCLUDED_DIRS:
            continue
        if typ == "tree":
            out.append(f"  {base}/")
        elif mode == "120000":
            out.append(f"  {base}  [symlink, not followed]")
        elif is_sensitive_name(base):
            out.append(f"  {base}  ({tk._human(size)})  [possible secret — contents not readable]")
        else:
            out.append(f"  {base}  ({tk._human(size)})")
    more = len(rows) - tk.MAX_LIST_ENTRIES
    tail = f"\n  … {more} more entries not shown" if more > 0 else ""
    return f"{tree.label}:{path or '.'}/  —  {len(out)} entries\n" + "\n".join(out) + tail


def read_tree_file(tree: GitTree, path: str, start_line: int = 1, max_lines: int = 200) -> str:
    try:
        path = _clean_path(path)
    except tk.SandboxError as e:
        return f"error: {e}"
    hit = tree.lookup(path)
    if hit is None:
        return f"error: {path!r} does not exist at {tree.label}"
    mode, typ, obj, size = hit
    if typ == "tree":
        return f"error: {path!r} is a directory (use list_dir)"
    if mode == "120000":
        target = tree.blobs([obj]).get(obj, b"").decode(errors="replace")
        return f"{path} is a symlink to {target!r} at {tree.label}; not followed."
    if Path(path).suffix.lower() in tk.BINARY_SUFFIXES:
        return f"{path} is a binary file ({tk._human(size)}); contents not shown."
    raw = tree.blobs([obj]).get(obj, b"")
    body = tk.render_text(path, raw, start_line, max_lines)
    return f"[{tree.label}] {body}"


def grep_tree(tree: GitTree, pattern: str, path: str = "", glob: str = "") -> str:
    try:
        path = _clean_path(path)
        rx = re.compile(pattern)
    except tk.SandboxError as e:
        return f"error: {e}"
    except re.error as e:
        return f"error: invalid regex {pattern!r}: {e}"
    try:
        rows = tree.entries(path, recursive=True)
    except tk.SandboxError as e:
        return f"error: {e}"
    files = [
        (name, obj) for mode, typ, obj, size, name in rows
        if typ == "blob" and mode != "120000"
        and not (set(name.split("/")) & tk.EXCLUDED_DIRS)
        and not any(is_sensitive_name(x) for x in name.split("/"))
        and Path(name).suffix.lower() not in tk.BINARY_SUFFIXES
        and (not glob or fnmatch.fnmatch(name.rsplit("/", 1)[-1], glob))
        and size <= 2_000_000
    ]
    matches: list[str] = []
    # Batched so a whole-repo grep is a handful of cat-file calls, not thousands.
    for i in range(0, len(files), 400):
        chunk = files[i:i + 400]
        blobs = tree.blobs([obj for _, obj in chunk])
        for name, obj in chunk:
            raw = blobs.get(obj, b"")
            if b"\0" in raw[:8192]:
                continue
            for n, line in enumerate(raw.decode(errors="replace").splitlines(), 1):
                if rx.search(line):
                    matches.append(f"{name}:{n}: {line.strip()[:200]}")
                    if len(matches) >= tk.MAX_GREP_MATCHES:
                        break
            if len(matches) >= tk.MAX_GREP_MATCHES:
                break
        if len(matches) >= tk.MAX_GREP_MATCHES:
            break
    return f"[{tree.label}] " + tk.format_matches(pattern, path or ".", matches)


def glob_paths(paths: list[str], pattern: str, label: str) -> str:
    """Paths matching a glob (`*` crosses `/`, so `**/*.py` and `*/driver.yaml` both work)."""
    pat = pattern.strip().lstrip("/")
    hits = [p for p in paths if fnmatch.fnmatch(p, pat)
            or fnmatch.fnmatch(p.rsplit("/", 1)[-1], pat)]
    hits.sort()
    if not hits:
        return f"[{label}] no paths match {pattern!r}"
    shown = hits[:MAX_GLOB_RESULTS]
    more = f"\n… {len(hits) - len(shown)} more not shown — narrow the pattern" if len(hits) > len(shown) else ""
    return f"[{label}] {len(hits)} path(s) match {pattern!r}\n" + "\n".join(shown) + more


# ── History tools ─────────────────────────────────────────────────────────────


def git_log(cwd: Path, label: str, rev: str = "HEAD", path: str = "", max_count: int = 20) -> str:
    try:
        rev = _check_rev(rev or "HEAD")
        path = _clean_path(path) if path else ""
    except tk.SandboxError as e:
        return f"error: {e}"
    n = max(1, min(int(max_count or 20), MAX_LOG_COMMITS))
    args = ["log", f"-n{n}", "--date=short", "--format=%h %ad %an%n    %s", rev]
    if path:
        args += ["--", path]
    out = _run(cwd, args)
    if out.returncode != 0:
        return f"error: git log failed: {out.stderr.decode(errors='replace').strip()[:300]}"
    body = out.stdout.decode(errors="replace").strip()
    return f"[{label}] git log {rev}{' -- ' + path if path else ''}\n" + (body or "(no commits)")


def git_show(cwd: Path, label: str, rev: str, path: str = "") -> str:
    """A commit's message and diff, with secret-bearing files left out."""
    try:
        rev = _check_rev(rev)
        if ".." in rev:
            raise tk.SandboxError("git_show takes one commit, not a range (use git_log for ranges)")
        path = _clean_path(path) if path else ""
    except tk.SandboxError as e:
        return f"error: {e}"
    head = _run(cwd, ["show", "--no-patch", "--format=commit %H%nAuthor: %an%nDate:   %ad%n%n%B", rev])
    if head.returncode != 0:
        return f"error: git show failed: {head.stderr.decode(errors='replace').strip()[:300]}"
    names = _run(cwd, ["show", "--format=", "--name-only", rev]).stdout.decode(errors="replace").split("\n")
    names = [n for n in names if n]
    allowed = [n for n in names if not any(is_sensitive_name(x) for x in n.split("/"))]
    if path:
        allowed = [n for n in allowed if n == path or n.startswith(path + "/")]
    withheld = len(names) - len([n for n in names if not any(is_sensitive_name(x) for x in n.split("/"))])
    text = f"[{label}] " + head.stdout.decode(errors="replace").strip()
    if withheld:
        text += f"\n\n({withheld} secret-bearing file(s) in this commit are not shown)"
    if not allowed:
        return text + "\n\n(no diff to show for the requested path)"
    diff = _run(cwd, ["show", "--format=", *_DIFF_FLAGS, rev, "--", *allowed])
    body = diff.stdout.decode(errors="replace").strip()
    preamble, hunks = tk._split_hunks(body)
    budget = max(tk.MAX_DIFF_CHARS - len(text) - 2, 2000)
    shown = tk._fit_hunks(preamble, hunks, budget) if hunks else tk._cap(body, budget)
    return text + "\n\n" + shown


def git_blame(cwd: Path, label: str, path: str, start_line: int = 1,
              line_count: int = 40, rev: str = "") -> str:
    try:
        path = _clean_path(path)
        rev = _check_rev(rev) if rev else ""
    except tk.SandboxError as e:
        return f"error: {e}"
    start = max(1, int(start_line or 1))
    count = max(1, min(int(line_count or 40), MAX_BLAME_LINES))
    args = ["blame", "--date=short", "-L", f"{start},+{count}"]
    if rev:
        args.append(rev)
    args += ["--", path]
    out = _run(cwd, args)
    if out.returncode != 0:
        return f"error: git blame failed: {out.stderr.decode(errors='replace').strip()[:300]}"
    return f"[{label}] git blame {path} -L {start},+{count}\n" + tk._cap(
        out.stdout.decode(errors="replace").rstrip(), tk.MAX_READ_CHARS)


# ── Linked PRs ────────────────────────────────────────────────────────────────

MAX_LINKED_PRS = 3

_PR_URL_RE = re.compile(r"github\.com/([\w.-]+/[\w.-]+)/pull/(\d+)")
_PR_REF_RE = re.compile(r"(?<![\w/.-])(?:([\w.-]+)/)?([\w.-]+)#(\d+)\b")


def linked_prs(texts: list[str], repo_names: tuple[str, ...], own: str,
               own_number: int) -> dict[str, list[str]]:
    """PRs the description or discussion names explicitly: full name -> ['pull/<n>'].

    Only qualified references count — a URL or `repo#n` / `owner/repo#n` — and
    only to the repositories this service knows. A bare `#476` is left alone: in
    a driver PR it usually means the other repo, and guessing wrong would hand
    the reviewer an unrelated PR as "the counterpart".
    """
    short = {n.split("/")[-1]: n for n in repo_names}
    found: dict[str, list[str]] = {}
    for text in texts:
        refs = list(_PR_URL_RE.findall(text or ""))
        refs += [(f"{o}/{n}" if o else short.get(n, ""), num)
                 for o, n, num in _PR_REF_RE.findall(text or "")]
        for full, num in refs:
            if full in repo_names:
                _add(found, full, num, own, own_number)
    # Keep the first few, in the order they were written.
    out: dict[str, list[str]] = {}
    kept = 0
    for full, refs in found.items():
        for ref in refs:
            if kept < MAX_LINKED_PRS:
                out.setdefault(full, []).append(ref)
                kept += 1
    return out


def _add(found: dict, full: str, num: str, own: str, own_number: int) -> None:
    ref = f"pull/{int(num)}"
    if (full == own and int(num) == own_number) or ref in found.get(full, []):
        return
    found.setdefault(full, []).append(ref)
