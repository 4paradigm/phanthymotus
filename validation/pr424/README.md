# PR424 local software validation (2026-12-01)

PR HEAD rechecked: e91ba0511be1dd193c0438ea640bcc2f4de32659. Latest main fetched: 9681cf4cf216c1b74afadce8e47229e2a3fa6cdb. Review discussion reports no code issues. Main still lacks PNG resolution/rendering and replacement cleanup. Cherry-picked the PR on main; additionally fixed stale scalar/array parent cells when the parent becomes an object (including empty objects). Unrelated omitted top-level fields remain intact.

No AGENTS.md found in the repository or checked ancestor directories. Followed CONTRIBUTING.md: minimal dependencies, vanilla JS, isolated branch. Existing main-repo stays on codex/piper-426-compat. No #392/#426 branch changes, shared configuration edits, SSH, robot access, deployment, PR mutation, comments or messages.

## Actual path

Independent publisher process emits sensor_msgs/CompressedImage with data bytes and image/png (also JPEG/depth), plus std_msgs/String JSON. ros2_bridge._resolve_msg_type chooses CompressedImage; subscribe converts msg.data to bytes and schedules the callback on Core asyncio. inspection registers topics, caches frames and fans out to /ws/bus/{topic}; images are binary and JSON text, with meta/ping filtered by Monitor. monitor-dashboard chooses CameraRenderer from the registry and passes registered format; PNG Blob MIME is image/png. JSON Latest decodes nested JSON and flattens one level. Internal keys encode path arrays, so a top-level `"a.b"` and a child `a.b` remain independent even though their display labels match. An explicitly supplied parent replaces only its own cells; omitted top-level fields remain intact. Empty objects retain a parent cell displaying `{}`.

## Isolation and evidence

WSL Ubuntu-22.04 host has no native ROS; existing motus-local-amd64:dev image has Humble and /venv. The revised start-isolated.sh configures a dedicated pr424-core container with worktree Core source copied to /work, its own fresh resource database, ROS_DOMAIN_ID=42 and RMW_IMPLEMENTATION=rmw_fastrtps_cpp. It mounts agent-core/deploy/dds-local.xml read-only at /opt/phanthy-motus/dds-local.xml and sets FASTRTPS_DEFAULT_PROFILES_FILE to that path. ROS_LOCALHOST_ONLY is unset before and after sourcing the ROS setup scripts. The FastDDS profile restricts DDS to loopback. pr424-validation is an internal Docker network with no external route. Docker uses the local log driver with max-size=10m and max-file=3. Publisher must remain a separate docker-exec Python process in that same container: both processes need the same network namespace, FastDDS implementation, domain 42 and profile. An independent bridge container does not share this loopback. Windows Edge reaches it through a temporary WSL loopback TCP forward. No existing containers were changed.

Before Core starts, the isolated container generates a two-day self-signed certificate with SANs `IP:127.0.0.1,DNS:localhost` for local validation only. The key and certificate stay inside the container. `publisher.py` trusts `/work/resource/certs/cert.pem` (override with `PR424_CA_CERT`) and verifies both the TLS certificate and hostname. It exits nonzero if certificate loading or any of the four registrations fails after applicable startup retries. The host browser has a separate trust store, so `ros_browser.py` retains its own `ignore_https_errors=True` exception.

ros_browser.py imports the **production Monitor dashboard module** into a minimal DOM harness served from the real Core origin. It uses real HTTP layout APIs and real WebSockets, no intercepted responses or mocked ROS. It does not exercise the whole application navigation shell. Three.js uses the production CDN import map; the test data path is entirely local. Thus this is local software integration, not fully network-disconnected browser dependency provisioning or target-board acceptance.

input.png/input.jpeg and uniform 1000mm 640x480 depth are explicitly generated SOFTWARE TEST INPUT, not camera captures. Four JSON phases cover full object, partial top-level replacement, null, and scalar-to-object; status omitted in subsequent frames remains ready.

**Historical evidence only:** browser-result.json and ros-core-monitor.png are early validation artifacts; the WSL Docker publisher → Core → browser chain has **not** been rerun with the revised TLS, domain, profile and logging configuration. They record PNG/JPEG decode, depth canvas pixels, four field states, refresh/rebuild using persisted layout, forced socket close with production automatic reconnect, deactivate closing sockets and revoking Blob URLs, and no page errors. browser.png is a separate renderer-only smoke test (not ROS evidence).

## Historical regression results (before this review fix)

- Windows focused Python: 15 passed; focused frontend: 20 passed.
- ROS Linux container: 34 passed across test_ros2_bridge_formats, test_ros2_bridge_spin_exit, test_topic_collision, test_detail_panel_reconnect, test_detail_panel_stale_notice, test_config_topic_refresh. Same latest-main baseline: 31 passed (three new format cases account for difference).
- Full frontend: branch 255 passed / 36 failed; latest-main checkout baseline 252 passed / identical 36 failures. An LF-normalized temporary branch web copy: 291 passed. Assertions unchanged. Failures come from newline-sensitive source extraction; temporary normalization is not committed.
- Image pytest auto-loading hits an existing old system pytest/new anyio plugin incompatibility. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 runs these synchronous tests successfully without modifying environment packages. One initial smaller run also printed an ignored event-loop destructor exception after 27 tests passed; the final 34-test run did not.
- git diff --check passed (Git warns about configured LF -> CRLF conversion).

## Reproduction

Run in PowerShell from the repository/worktree root. Requires the existing local image, WSL distribution, Edge, Python/Node. Dependencies are installed only under .testdeps. The script derives ROOT from its own location; an explicit ROOT environment variable may override it in WSL. These commands describe a future rerun, not validation performed for this review fix.

```powershell
python -m pip install --target .testdeps playwright fastapi uvicorn
wsl -d Ubuntu-22.04 -- bash validation/pr424/start-isolated.sh
wsl -d Ubuntu-22.04 -- docker exec -d pr424-core bash -lc 'source /opt/ros/humble/setup.bash; source /ros_ws/install/setup.bash; unset ROS_LOCALHOST_ONLY; /venv/bin/python /source/validation/pr424/publisher.py'
# Check the mounted profile, DDS environment, Core startup self-check and log rotation:
wsl -d Ubuntu-22.04 -- docker exec pr424-core bash -lc 'test -r "$FASTRTPS_DEFAULT_PROFILES_FILE"; env | grep -E "^(ROS_DOMAIN_ID|RMW_IMPLEMENTATION|FASTRTPS_DEFAULT_PROFILES_FILE|ROS_LOCALHOST_ONLY)="'
wsl -d Ubuntu-22.04 -- docker logs pr424-core
wsl -d Ubuntu-22.04 -- docker inspect --format '{{json .HostConfig.LogConfig}}' pr424-core
# Keep this command running in a separate terminal:
wsl -d Ubuntu-22.04 -- python3 validation/pr424/forward.py
$env:PYTHONPATH="$PWD/.testdeps"
python validation/pr424/ros_browser.py
node --test 'agent-core/web/js/*.test.mjs'
wsl -d Ubuntu-22.04 -- docker exec -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pr424-core bash -lc 'cd /work; /venv/bin/python -m pytest tests/test_ros2_bridge_formats.py tests/test_ros2_bridge_spin_exit.py tests/test_topic_collision.py tests/test_detail_panel_reconnect.py tests/test_detail_panel_stale_notice.py tests/test_config_topic_refresh.py -q'
# Stop the forward with Ctrl+C, then remove only task-owned resources:
wsl -d Ubuntu-22.04 -- docker rm -f pr424-core
wsl -d Ubuntu-22.04 -- docker network rm pr424-validation
```

Before accepting a rerun, confirm the profile is readable, the environment shows domain 42 / rmw_fastrtps_cpp / the mounted profile with ROS_LOCALHOST_ONLY absent, the Core DDS isolation startup self-check passes, and docker inspect reports local / max-size=10m / max-file=3. Then run the publisher and browser checks and regenerate the evidence; the old artifacts alone do not validate this configuration.

Shell scripts must be LF (Git on Windows may convert them; normalize this test script before invoking bash if needed). start-isolated.sh expects no pre-existing resources with those task-specific names. For LF frontend comparison, copy agent-core/web to a temporary directory, replace CRLF with LF in .js/.mjs there, then node --test that directory's js/*.test.mjs; do not edit test assertions.

Remaining target checks: actual producer format/encoding and sustained rates, ARM/browser memory over long runs, network QoS and target reconnect behavior. No development board/hardware acceptance performed.
