set -e
ROOT="${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
docker network create --internal pr424-validation
docker run -d --name pr424-core --network pr424-validation \
  --log-driver local --log-opt max-size=10m --log-opt max-file=3 \
  -p 127.0.0.1:18425:15678 -e ROS_DOMAIN_ID=42 \
  -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/opt/phanthy-motus/dds-local.xml \
  -v "$ROOT/agent-core/deploy/dds-local.xml:/opt/phanthy-motus/dds-local.xml:ro" \
  -v "$ROOT:/source:ro" --entrypoint bash motus-local-amd64:dev \
  -lc '
    set -e
    unset ROS_LOCALHOST_ONLY
    cp -a /source/agent-core/. /work/ || exit 1
    source /opt/ros/humble/setup.bash
    source /ros_ws/install/setup.bash
    unset ROS_LOCALHOST_ONLY
    test -r "$FASTRTPS_DEFAULT_PROFILES_FILE" || exit 1
    cd /work || exit 1
    mkdir -p resource/certs || exit 1
    openssl req -x509 -newkey rsa:2048 -nodes -days 2 \
      -subj "/CN=localhost" \
      -addext "subjectAltName=IP:127.0.0.1,DNS:localhost" \
      -keyout resource/certs/key.pem \
      -out resource/certs/cert.pem || exit 1
    exec /venv/bin/python src/start.py
  '
