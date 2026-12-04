set -e
ROOT=/mnt/d/phanthymotus-driver/.worktrees/main-pr424
docker network create --internal pr424-validation
docker run -d --name pr424-core --network pr424-validation -p 127.0.0.1:18425:15678 -e ROS_DOMAIN_ID=224 -e ROS_LOCALHOST_ONLY=1 -v "$ROOT:/source:ro" --entrypoint bash motus-local-amd64:dev -lc 'cp -a /source/agent-core/. /work/; source /opt/ros/humble/setup.bash; source /ros_ws/install/setup.bash; exec /venv/bin/python src/start.py'
