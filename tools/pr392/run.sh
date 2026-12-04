#!/usr/bin/env bash
set -euo pipefail
# Run inside WSL from /mnt/d/phanthymotus-pr392.
ROOT=$(pwd)
NAME=motus-pr392-repro
# New container only. Refuses to overwrite any existing container with this name.
docker run -d --name "$NAME" --network bridge \
  -p 127.0.0.1:16393:15678 -e ROS_DOMAIN_ID=193 -e ROS_LOCALHOST_ONLY=1 \
  -e DB_PATH=/tmp/pr392/data.db -e PYTHONPATH=/src392/src:/tmp/pr392 \
  -v "$ROOT/agent-core:/src392:ro" -v "$ROOT/tools/pr392:/test392:ro" \
  -w /tmp --entrypoint bash motus-local-amd64:dev -lc 'mkdir -p /tmp/pr392; sleep infinity'
docker exec "$NAME" python3 -m pip install -r /test392/requirements.txt
docker exec "$NAME" bash -lc 'cp /test392/*_host.py /test392/publisher.py /tmp/pr392/; ln -s /src392/web /tmp/pr392/web'
docker exec -d -w /tmp/pr392 "$NAME" bash -lc 'source /opt/ros/humble/setup.bash; python3 -m uvicorn full_host:app --host 0.0.0.0 --port 15678 > /tmp/pr392/full-core.log 2>&1'
docker exec -d "$NAME" bash -lc 'source /opt/ros/humble/setup.bash; python3 /tmp/pr392/publisher.py > /tmp/pr392/publisher.log 2>&1'
echo 'Core: http://127.0.0.1:16393 ; run browser.py with PR392_BASE=http://127.0.0.1:16393'
