# driveos-builder — compiler image for the native pieces of the DRIVE OS line
#
# The DRIVE OS images only *run* things; whatever needs nvcc, cuDNN headers or
# TensorRT headers is built here, once, and the result is published to COS and
# pinned by sha256 (perception/deploy/driveos/requirements.cuda.lock,
# utils/install_whisper_turbo.py DOS70_RUNTIME, utils/model_downloader.py).
# build.sh beside this file has the recipes.
#
# FROM the DRIVE OS base so everything links the target's glibc (Ubuntu 24.04)
# and its CUDA 12.8 / TensorRT 10.13.1 runtime, captured from the A3 ADU. The
# compilers and headers come from NVIDIA's SBSA apt repo: nvcc and cuDNN dev
# packages pinned to the runtime's versions, TensorRT headers 10.13.0.35 (the
# same minor as the runtime and the Python bindings — the plugin API does not
# change within a minor). Only headers and compilers are installed from there;
# the runtime libraries stay the DRIVE OS (Tegra) ones from the base.
#
# Build it on an arm64 host with a GPU-capable Docker (Thor was used):
#   docker build -t local/driveos-builder:dos70 deploy/driveos-builder
ARG BASE_IMAGE=bj-warehouse.tencentcloudcr.com/phanthy-motus/driveos-base:dos70-jazzy
FROM ${BASE_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        wget gnupg ca-certificates git build-essential ninja-build cmake patch \
        python3-dev python3-pip python3-venv python3-setuptools python3-wheel python3-packaging \
    && wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb \
    && dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb && apt-get update \
    && apt-get install -y --no-install-recommends \
        cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-nvrtc-dev-12-8 cuda-nvtx-12-8 cuda-profiler-api-12-8 \
        libcublas-dev-12-8 libcufft-dev-12-8 libcurand-dev-12-8 libcusparse-dev-12-8 \
        libcudnn9-dev-cuda-12=9.7.1.26-1 libcudnn9-cuda-12=9.7.1.26-1 \
        libnvinfer-headers-dev=10.13.0.35-1+cuda12.9 libnvinfer-headers-plugin-dev=10.13.0.35-1+cuda12.9 \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda-12.8/bin:$PATH CUDA_HOME=/usr/local/cuda-12.8
# Every build here targets Thor on DRIVE OS 7: sm_101 in CUDA 12 numbering.
ENV CMAKE_CUDA_ARCHITECTURES=101 TORCH_CUDA_ARCH_LIST=10.1
