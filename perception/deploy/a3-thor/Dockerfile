FROM ros:jazzy-ros-base-noble

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-numpy python3-opencv python3-yaml python3-pip python3-websockets \
    libgl1 libglib2.0-0 libgomp1 \
    ros-jazzy-rmw-fastrtps-cpp ros-jazzy-sensor-msgs ros-jazzy-std-msgs \
    && rm -rf /var/lib/apt/lists/*

COPY perception/deploy/a3-thor/requirements.lock /tmp/a3-perception-requirements.lock
RUN python3 -m pip install --no-cache-dir --break-system-packages --only-binary=:all: \
    --require-hashes -r /tmp/a3-perception-requirements.lock && \
    rm -f /tmp/a3-perception-requirements.lock

WORKDIR /work
COPY perception/main.py /work/main.py
COPY perception/plugins/ /work/plugins/
COPY perception/utils/ /work/utils/
COPY perception/tools/check_vop_onnx.py /work/tools/check_vop_onnx.py
COPY perception/deploy/a3-thor/config.yaml /work/config.yaml
COPY perception/deploy/a3-thor/service.yml /deploy/service.yml

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/work \
    ROS_DOMAIN_ID=42 \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    VOP_MODEL_DIR=/models/vop

RUN /ros_entrypoint.sh python3 -c "import onnxruntime; from plugins.vop import VideoObjectPerceptionPlugin; from plugins.vision_onnx import OnnxDetectionSession; print('[build] perception vop ONNX backend importable')"

# The runtime /models bind mount must not shadow the verified build artifact.
ARG VOP_ONNX_MANIFEST_SIZE
ARG VOP_ONNX_MANIFEST_SHA256
RUN python3 -u -c "import os; from utils.model_downloader import fetch_a3_vop_onnx; from utils.model_progress import fetch_status; fetch_a3_vop_onnx('/opt/a3-vop', int(os.environ.get('VOP_ONNX_MANIFEST_SIZE') or 0), os.environ.get('VOP_ONNX_MANIFEST_SHA256'), fetch_status(print, 'A3 VOP')[0])"

EXPOSE 15720
CMD ["python3", "/work/main.py"]
