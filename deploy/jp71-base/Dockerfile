# jp71-base — base image for NVIDIA JetPack 7.1 (L4T R38.x, Jetson Thor,
# Ubuntu 24.04, Python 3.12, ROS 2 Jazzy, CUDA 13.0, cuDNN 9, TensorRT 10.x).
# Built by deploy/prepare_jp71_base.sh; perception and actucore build FROM it
# (perception/Dockerfile.jazzy, actucore/Dockerfile.jazzy, LINE=jp71).
#
# Self-contained, like jetson-base:jp*-torch and driveos-base:dos70-jazzy-r2:
# ROS 2 Jazzy, the CUDA 13 runtime, cuDNN 9, TensorRT 10.x and its Python 3.12
# bindings live inside the image. The host provides only the GPU driver
# (libcuda and nvgpu userland), injected by nvidia-container-runtime, so the
# resulting image runs identically on any JetPack 7.1 Thor robot regardless of
# whether the host has ROS 2 or TensorRT packages installed.
#
# Reference COS capture tarball for jetson-base:jp71-jazzy:
#   public/jetson-base/jp71/jp71-runtime.tar.gz
#   sha256: 4e50b78e4c27b9f5101f01438b0162b03220e1b76a99fb9b926afda15d2f9ef3

ARG UBUNTU_IMAGE=local/ubuntu-base:noble-24.04.4-arm64
FROM ${UBUNTU_IMAGE}

ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG ROS_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu
ARG ROS_KEY_URL=""
ARG PYPI_MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple/
# Fallback pip spec when the host runtime capture did not include cp312
# python3-libnvinfer bindings (e.g. "tensorrt_cu13_bindings==10.14.1.48").
ARG TRT_BINDINGS_SPEC=""

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    # Ubuntu 24.04 marks the system Python as externally managed (PEP 668).
    # Images built from this base are single-purpose containers; a venv would
    # hide the ROS 2 Jazzy Python packages behind a second interpreter.
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=${PYPI_MIRROR}

# ── APT mirror (Noble uses deb822 sources; ports.ubuntu.com is arm64) ───────
# build-essential / cmake / python3-dev are required by `colcon build
# --packages-select audio_msgs` in both downstream Dockerfiles
# (perception/Dockerfile.jazzy, actucore/Dockerfile.jazzy, LINE=jp71), matching
# deploy/driveos-base/Dockerfile.
RUN if [ -n "${APT_MIRROR}" ]; then \
        sed -i "s|http://ports.ubuntu.com|http://${APT_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg locales tzdata \
        python3 python3-pip python3-dev python3-numpy \
        build-essential cmake && \
    rm -rf /var/lib/apt/lists/*

# ── ROS 2 Jazzy (Ubuntu 24.04) ──────────────────────────────────────────────
# ros-base + Fast DDS: matches every other container on the robot
# (ROS_DOMAIN_ID=42 + loopback DDS profile). Derive the GPG key URL from
# ROS_MIRROR so --mirror tencent / --mirror none do not hardcode TUNA.
RUN KEY_URL="${ROS_KEY_URL}" && \
    if [ -z "${KEY_URL}" ]; then \
        case "${ROS_MIRROR}" in \
            *tuna.tsinghua.edu.cn*) KEY_URL="https://mirrors.tuna.tsinghua.edu.cn/rosdistro/ros.key" ;; \
            *) KEY_URL="https://raw.githubusercontent.com/ros/rosdistro/master/ros.key" ;; \
        esac; \
    fi && \
    curl -fsSL "${KEY_URL}" -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo "deb [arch=arm64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] ${ROS_MIRROR} noble main" \
        > /etc/apt/sources.list.d/ros2.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ros-jazzy-ros-base ros-jazzy-rmw-fastrtps-cpp \
        python3-colcon-common-extensions && \
    rm -rf /var/lib/apt/lists/*

# ── CUDA 13 runtime + cuDNN 9 + TensorRT 10.x, captured from JetPack 7.1 ────
# Layout of the capture (see prepare_jp71_base.sh capture):
#   cuda/lib/   → /usr/local/cuda/lib64      (libcudart.so.13, cuBLAS, cuFFT, cuDNN 9, …)
#   trt/lib/    → /usr/lib/aarch64-linux-gnu (libnvinfer.so.10, plugin, onnxparser)
#   trt/py/     → /usr/lib/python3/dist-packages (optional host cp312 tensorrt bindings)
#   MANIFEST    → /etc/jp71.env
# Bind-mounted rather than COPY'd so the multi-GB libraries are only stored in
# one layer.
RUN --mount=type=bind,source=runtime,target=/tmp/jp71-runtime \
    set -e; cd /tmp/jp71-runtime && sha256sum --strict -c SHA256SUMS && \
    mkdir -p /usr/local/cuda/lib64 && \
    cp -a cuda/lib/. /usr/local/cuda/lib64/ && \
    cp -a trt/lib/. /usr/lib/aarch64-linux-gnu/ && \
    if [ -d trt/py/tensorrt ]; then \
        mkdir -p /usr/lib/python3/dist-packages && \
        cp -a trt/py/. /usr/lib/python3/dist-packages/; \
    fi && \
    # ctypes.util.find_library("cudart") — used by utils/tensorrt_runtime.py
    # and the VITS2 CUDA runner — resolves the unversioned soname via ldconfig.
    ln -sf libcudart.so.13 /usr/local/cuda/lib64/libcudart.so && \
    echo /usr/local/cuda/lib64 > /etc/ld.so.conf.d/cuda.conf && ldconfig && \
    cp MANIFEST /etc/jp71.env

# ── TensorRT Python bindings fallback (only when host capture lacked trt/py) ─
# When the host had python3-libnvinfer (cp312), `import tensorrt` already works
# against the exact host ABI. Otherwise install TRT_BINDINGS_SPEC (e.g.
# tensorrt_cu13_bindings==<ver>) and expose it as `tensorrt`.
RUN if python3 -c "import tensorrt" 2>/dev/null; then \
        echo "[jp71-base] using captured host cp312 tensorrt bindings"; \
    else \
        if [ -z "${TRT_BINDINGS_SPEC}" ]; then \
            echo "[error] Host capture had no cp312 tensorrt bindings and TRT_BINDINGS_SPEC is empty." >&2; \
            echo "        Either install python3-libnvinfer before capture, or pass --trt-bindings 'tensorrt_cu13_bindings==<ver>'." >&2; \
            exit 1; \
        fi && \
        pip3 install --no-deps "${TRT_BINDINGS_SPEC}" && \
        PYSITE="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" && \
        printf '%s\n' \
            '"""Expose the bindings-only TensorRT wheel as `tensorrt` (see jp71-base)."""' \
            'from tensorrt_bindings import *  # noqa: F401,F403' \
            'from tensorrt_bindings import __version__ as __version__' \
            > "${PYSITE}/tensorrt.py"; \
    fi

# Verify libnvinfer + rclpy resolution at build time (no GPU required for import).
RUN python3 -c 'import ctypes.util, tensorrt; assert ctypes.util.find_library("cudart"); print("[jp71-base] tensorrt", tensorrt.__version__, "| cudart:", ctypes.util.find_library("cudart"))' && \
    bash -c 'source /opt/ros/jazzy/setup.bash && python3 -c "import rclpy; print(\"[jp71-base] rclpy ok\")"'

ENV PATH=/usr/local/cuda/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    ROS_DISTRO=jazzy \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
