# driveos-base — base image for the NVIDIA DRIVE OS line (Thor on DRIVE OS 7,
# i.e. the AgiBot A3's ADU). Built by deploy/prepare_driveos_base.sh; perception
# and actucore build FROM it (perception/Dockerfile.jazzy,
# actucore/Dockerfile.jazzy, LINE=driveos). Plays the role jetson-base:jp*-torch plays for
# the JetPack lines.
#
# Self-contained, like jetson-base: ROS, the CUDA runtime and TensorRT live in
# the image. The host provides only the GPU driver (libcuda and the nvgpu
# userland), which the nvidia container runtime injects. The first A3 image
# (phanthymotus #463) bind-mounted /opt/ros/jazzy, /usr/local/cuda-12.8 and
# libnvinfer* from the host instead, which tied every image to one machine's
# exact install and made a DRIVE OS host without ROS Jazzy unable to run it.
#
# Why not the PyPI/apt CUDA and TensorRT: those are SBSA builds. DRIVE OS ships
# its own aarch64 (Tegra) CUDA 12.8 and TensorRT 10.13.1, and those are the
# libraries the reference engines were compiled and verified against. So the
# runtime libraries come from a DRIVE OS host, captured once with
# `prepare_driveos_base.sh capture` into a tarball with a sha256 manifest.

ARG UBUNTU_IMAGE=local/ubuntu-base:noble-24.04.4-arm64
FROM ${UBUNTU_IMAGE}

ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG ROS_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu
ARG PYPI_MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple/

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    # Ubuntu 24.04 marks the system Python as externally managed (PEP 668).
    # Images built from this base are single-purpose containers; a venv would
    # only hide the ROS Python packages behind a second interpreter.
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=${PYPI_MIRROR}

# ── APT mirror. Noble uses deb822 sources. ports.ubuntu.com is the arm64 archive.
RUN if [ -n "${APT_MIRROR}" ]; then \
        sed -i "s|http://ports.ubuntu.com|http://${APT_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg locales tzdata \
        python3 python3-pip python3-dev python3-numpy \
        build-essential cmake git && \
    rm -rf /var/lib/apt/lists/*

# ── ROS 2 Jazzy (the distro DRIVE OS 7's Ubuntu 24.04 pairs with) ───────────
# ros-base, not desktop: nothing here draws a window. Fast DDS is the RMW every
# other container on the robot uses (ROS_DOMAIN_ID=42 + the loopback profile).
RUN curl -fsSL https://mirrors.tuna.tsinghua.edu.cn/rosdistro/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo "deb [arch=arm64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] ${ROS_MIRROR} noble main" \
        > /etc/apt/sources.list.d/ros2.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ros-jazzy-ros-base ros-jazzy-rmw-fastrtps-cpp \
        python3-colcon-common-extensions && \
    rm -rf /var/lib/apt/lists/*

# ── CUDA runtime + TensorRT, captured from a DRIVE OS host ──────────────────
# Layout of the capture (see prepare_driveos_base.sh capture):
#   cuda/lib/   → /usr/local/cuda/lib64     (libcudart, libcublas*, libnvrtc*, …)
#   trt/lib/    → /usr/lib/aarch64-linux-gnu (libnvinfer*, libnvonnxparser*)
#   MANIFEST    versions, recorded as /etc/driveos.env
# Bind-mounted, not COPY'd: a COPY is a layer of its own, so the capture was
# stored twice — once as copied in and once where `cp` put it (2.37 GB each
# with r2's cuDNN). The mount leaves only the installed copy.
RUN --mount=type=bind,source=runtime,target=/tmp/driveos-runtime \
    set -e; cd /tmp/driveos-runtime && sha256sum --strict -c SHA256SUMS && \
    mkdir -p /usr/local/cuda/lib64 && \
    cp -a cuda/lib/. /usr/local/cuda/lib64/ && \
    cp -a trt/lib/. /usr/lib/aarch64-linux-gnu/ && \
    # find_library("cudart") — used by perception's TensorRT runtime and the
    # VITS2 runner — only finds an unversioned name in the ldconfig cache.
    ln -sf libcudart.so.12 /usr/local/cuda/lib64/libcudart.so && \
    echo /usr/local/cuda/lib64 > /etc/ld.so.conf.d/cuda.conf && ldconfig && \
    cp MANIFEST /etc/driveos.env

# ── TensorRT Python bindings ───────────────────────────────────────────────
# The bindings-only wheel: it links against the system libnvinfer above rather
# than pulling NVIDIA's SBSA runtime wheels. Its module is `tensorrt_bindings`;
# the shim makes `import tensorrt` work as it does on the JetPack lines.
# 10.13.0.35 bindings drive the DRIVE OS 10.13.1 runtime — verified on the A3
# ADU by #463 (VOP, depth, pose, OCR and VITS2 all ran through it).
# (--hash is only accepted inside a requirements file, hence the printf.)
RUN printf '%s\n' 'tensorrt_cu12_bindings==10.13.0.35 --hash=sha256:99fdcbb5729c60d9fe70ab4f27eda1d289fda4d3f14aac9be86d848645ed06e6' \
        > /tmp/trt.txt && \
    pip3 install --require-hashes --no-deps -r /tmp/trt.txt && rm /tmp/trt.txt && \
    PYSITE="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" && \
    printf '%s\n' \
        '"""Expose the bindings-only TensorRT wheel as `tensorrt` (see driveos-base)."""' \
        'from tensorrt_bindings import *  # noqa: F401,F403' \
        'from tensorrt_bindings import __version__ as __version__' \
        > "${PYSITE}/tensorrt.py"

# The import resolves libnvinfer without a GPU, so this catches a capture that
# is missing a library at build time instead of on the robot. Creating a
# runtime needs libcuda, which only exists under the nvidia runtime.
RUN python3 -c 'import tensorrt; print("[driveos-base] tensorrt", tensorrt.__version__)' && \
    bash -c 'source /opt/ros/jazzy/setup.bash && python3 -c "import rclpy; print(\"[driveos-base] rclpy ok\")"'

ENV PATH=/usr/local/cuda/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    ROS_DISTRO=jazzy \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
