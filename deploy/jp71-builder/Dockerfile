# jp71-builder — compiler image for the native artefacts of JetPack 7.1 (Thor)
#
# Runtime images (perception / actucore) never compile C++/CUDA code. Everything
# needing nvcc, cuDNN headers or TensorRT headers is compiled here once on a
# Thor / arm64 machine, uploaded to COS, and pinned by URL + SHA256 in:
#   - perception/deploy/jp71/requirements.cuda.lock (onnxruntime-gpu, sherpa-onnx)
#   - perception/utils/install_whisper_turbo.py     (optional jp71 whisper runtime)
#
# FROM jetson-base:jp71-jazzy so every binary links Ubuntu 24.04's glibc and the
# JetPack 7.1 CUDA 13.0 / cuDNN 9 / TensorRT 10.x runtime captured from the host.
# Compilers and dev headers come from NVIDIA's Ubuntu 24.04 sbsa CUDA repo; the
# runtime libraries in /usr/local/cuda/lib64 remain the captured JetPack 7.1 ones.
#
# Build on an arm64 host (recommended: a JetPack 7.1 Thor machine):
#   docker build -t local/jp71-builder:jp71 deploy/jp71-builder
ARG BASE_IMAGE=bj-warehouse.tencentcloudcr.com/phanthy-motus/jetson-base:jp71-jazzy
FROM ${BASE_IMAGE}

ARG CUDA_APT_VERSION=13-0
ARG CUDA_HOME_DIR=/usr/local/cuda-13.0
# In CUDA 13 numbering, Jetson Thor is sm_110 (CUDA 12 numbered it sm_101).
ARG CUDA_ARCH=110
ARG TORCH_CUDA_ARCH=11.0
ARG CUDNN_DEV_PKG="libcudnn9-dev-cuda-13=9.12.0.46-1 libcudnn9-cuda-13=9.12.0.46-1 libcudnn9-headers-cuda-13=9.12.0.46-1"
ARG TRT_DEV_PKGS="libnvinfer-headers-dev=10.13.3.9-1+cuda13.0 libnvinfer-headers-plugin-dev=10.13.3.9-1+cuda13.0"

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl wget gnupg ca-certificates git build-essential ninja-build cmake patch \
        python3-dev python3-pip python3-venv python3-setuptools python3-wheel python3-packaging \
    && curl -fsSL --retry 3 -o cuda-keyring_1.1-1_all.deb \
        https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb \
    && echo "6ea7d2737648936820e85677177957a0f6521b840d98eb0bbae0a4f003fa7249  cuda-keyring_1.1-1_all.deb" | sha256sum -c - \
    && dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb && apt-get update \
    && apt-get install -y --no-install-recommends \
        cuda-nvcc-${CUDA_APT_VERSION} \
        cuda-cudart-dev-${CUDA_APT_VERSION} \
        cuda-nvrtc-dev-${CUDA_APT_VERSION} \
        cuda-nvtx-${CUDA_APT_VERSION} \
        cuda-profiler-api-${CUDA_APT_VERSION} \
        libcublas-dev-${CUDA_APT_VERSION} \
        libcufft-dev-${CUDA_APT_VERSION} \
        libcurand-dev-${CUDA_APT_VERSION} \
        libcusparse-dev-${CUDA_APT_VERSION} \
        ${CUDNN_DEV_PKG} \
        ${TRT_DEV_PKGS} \
    && rm -rf /var/lib/apt/lists/*

ENV PATH=${CUDA_HOME_DIR}/bin:${PATH} \
    CUDA_HOME=${CUDA_HOME_DIR} \
    CPLUS_INCLUDE_PATH=${CUDA_HOME_DIR}/include/cccl \
    CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH}
