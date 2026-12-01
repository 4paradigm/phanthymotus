# PR #392 local software integration

Worktree: `D:\phanthymotus-pr392`; branch: `codex/monitor-jpeg-392`.
Latest main fetched: `9681cf4cf216c1b74afadce8e47229e2a3fa6cdb`.
PR HEAD re-queried: `d4e22d081ac8b0d39f54391c12f69f62b4cac434` (open).
Latest review reported no issues. Earlier review identified decode starvation and
optional Pillow imports at collection; the PR's second commit already fixes both.
No applicable AGENTS.md was found in the repository or its ancestor directories.
CONTRIBUTING.md was read. The original clean main-repo checkout on
`codex/piper-426-compat` and the driver checkout were not modified.

Main does not have this feature. Both PR commits were cherry-picked onto main.
An additional same-topic replacement leak was fixed: remove the old map entry
before closing its socket; clear stale/retry timers, unmount the renderer, remove
its element. The new replacement regression checks cleanup ordering.

JPEG freshness follows successful display-element load, without a second decode.
Only one image loads at a time; latest pending bytes replace older pending bytes.
Before first success the card waits. After 10 seconds without success the header
notice appears and last good image stays. Good recovery clears the notice.
Metadata, heartbeats, empty frames and decode errors do not renew freshness.
Socket, card identity, generation and sequence guards reject late callbacks.
URL video streams are outside this change.

## Reproduction

Prerequisites: local WSL Docker and existing ROS Humble amd64 development image
`motus-local-amd64:dev` (image/environment fingerprints are in environment.txt).
The test uses generated JPEGs explicitly marked SOFTWARE TEST INPUT ONLY.
No board, SSH, robot, deployment, or hardware acceptance is involved.

From PowerShell:

```powershell
Set-Location D:\phanthymotus-pr392
python -m venv .venv-392
.\.venv-392\Scripts\python -m pip install playwright pillow
wsl -e bash -lc 'cd /mnt/d/phanthymotus-pr392; bash tools/pr392/run.sh'
$env:PR392_BASE='http://127.0.0.1:16393'
.\.venv-392\Scripts\python tools/pr392/browser.py
node --test agent-core/web/js/camera-load.test.mjs agent-core/web/js/monitor-stale.test.mjs agent-core/web/js/monitor-replacement.test.mjs agent-core/web/js/camera-stream.test.mjs
node --test agent-core/web/js/*.test.mjs
```

The reproducible run uses `motus-pr392-repro`, port 16393, ROS domain 193.
The original evidence run used `motus-pr392-amd64`, port 16392, domain 192.
Both use a private bridge, localhost-only ROS, no Docker socket/host network,
and independent container-local `/tmp/pr392` database, control files and logs.
The script refuses to reuse an existing container name. Cleanup, if desired:
`wsl -e docker stop motus-pr392-repro` (only that container).

Full Core `start.app` and its actual lifespan run under full_host.py. Test-only
routes register two topics, serve a focused Monitor page and control independent
ROS publisher process input. The focused page uses the actual Monitor module and
CameraRenderer; the registry is limited to JPEG to avoid unrelated Three.js CDN
requirements. It does not validate normal dashboard navigation or other renderers.
DDS payloads traverse production ros2_bridge and inspection WebSocket routes;
no frames are injected into the backend fan-out queues and no WebSockets mocked.
core_host.py can separately host only the production data plane, but the final
browser-full.log and evidence images are from the complete Core application.

## Results

- Related Node tests: 18 passed.
- Full Node: 262 passed / 36 failed. Latest-main baseline: 252 passed / 36 failed.
  Failure names are identical; failures-current.txt and failures-main.txt record them.
- Related Core Python: 18 passed (pytest-related.log).
- Full Core Python, complete repository snapshots: current 1766 passed / 4 failed
  subtests / 35 subtests passed; main 1765 passed / 5 failed / 35 subtests passed.
  The four shared failures are ControlRendererRegistration's two static-source
  checks for detail-panel.js and monitor-dashboard.js: main uses a shared renderer
  registry, while these tests still expect renderer names directly in each view.
  Main also failed test_repeats_each_get_their_own_seed once. Sequential rechecks
  with separate DB_PATH values passed that benchmark on both revisions and
  reproduced exactly the four shared registration subtest failures. Original
  failures and rechecks are retained; the full suites are not reported as green.
- Browser: all assertions passed, 293 binary frames, 4 heartbeats, 0 page errors.
  Checks: initial wait, normal streaming, stop with heartbeats, corrupt frames,
  recovery, independent cards, refresh, automatic WebSocket reconnect, deactivate.
- Optional browser helper collected successfully without tests (not counted as passes).
- `git diff --check` passed.

Python command used (inside the isolated container):

```bash
cd /src392
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python3 -m pytest -p pytest_asyncio.plugin tests -q
```

The async plugin is explicitly loaded; ambient ROS launch plugins are excluded
consistently for both revisions. No test assertions or thresholds were weakened.
Final Python runs use full `git archive HEAD` and `git archive origin/main`
repository snapshots (not only agent-core), extracted into separate container
folders, with the same Python packages and plugin settings. Initial partial-tree
runs produced missing-file failures and are superseded by these complete runs.

To reproduce a complete snapshot regression after run.sh, from PowerShell:

```powershell
git archive --format=tar --output=tools/pr392/current-repo.tar HEAD
wsl -e docker cp /mnt/d/phanthymotus-pr392/tools/pr392/current-repo.tar motus-pr392-repro:/tmp/pr392/current-repo.tar
wsl -e docker exec motus-pr392-repro bash -lc 'mkdir -p /tmp/pr392/check; tar -xf /tmp/pr392/current-repo.tar -C /tmp/pr392/check; cd /tmp/pr392/check/agent-core; DB_PATH=/tmp/pr392/check.db PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python3 -m pytest -p pytest_asyncio.plugin tests -q'
```

For main use origin/main instead of HEAD and separate archive/check/database paths.
Log files have only trailing whitespace normalized for git diff checks.

Remaining target-environment checks: target architecture/browser, camera and DDS
rates, long-running memory/performance, real camera disconnect/recovery. Local
software tests are not hardware acceptance. No official PR was changed, merged,
closed, or commented on; only a separate personal fork branch is pushed.

Base image ID: sha256:cc7c278ff4df11174302084a710f6cea43d1374d51a69929de49c4b80495240b (amd64).
