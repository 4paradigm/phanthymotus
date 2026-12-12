#!/usr/bin/env bash
# prepare_driveos_base.sh — build driveos-base:dos70-jazzy and push it to TCR
#
# The base image for the NVIDIA DRIVE OS line (Thor on DRIVE OS 7 — the AgiBot
# A3's ADU). What jetson-base:jp*-torch is to the JetPack lines: perception and
# actucore build FROM it via `build_perception.sh / build_actucore.sh
# --driveos-version 7.0`. Contents and rationale: deploy/driveos-base/Dockerfile.
#
# Two steps, on two machines, because the inputs live in two places:
#
#   1. capture — on a DRIVE OS host (the ADU). Read-only: packs the host's CUDA
#      12.8 runtime and TensorRT 10.13 libraries into a tarball with a sha256
#      manifest. These are DRIVE OS (Tegra) builds; the SBSA ones on PyPI and
#      NVIDIA's apt repo are not what the reference engines were verified on.
#      Only needed for a new DRIVE OS release: the capture the current base was
#      built from is on COS (RUNTIME_URL below), so `build` fetches it itself.
#
#        ./prepare_driveos_base.sh capture --out /tmp/driveos70-runtime.tar.gz
#
#   2. build — on a build host with registry credentials (deploy/.env), e.g.
#      the VPC host (cross-builds arm64 through qemu) or any arm64 machine.
#      Without --runtime it downloads RUNTIME_URL and checks RUNTIME_SHA256, the
#      way model_downloader pins engines; the ADU need not be reachable.
#
#        ./prepare_driveos_base.sh build [--runtime <capture.tar.gz>] \
#            [--no-push] [--mirror tuna|tencent|none]
#
# After a new capture: upload it next to the current one on COS and update the
# two pins below in the same commit that rebuilds the base, so the image on TCR
# and the input this file names stay the same thing.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DOS_ARG=70

# The capture driveos-base:dos70-jazzy was built from (2026-12-11, A3 ADU,
# DRIVE OS 7.0.4.0: CUDA 12.8.90, TensorRT 10.13.1). Public, like the dos70
# engines: the base image on TCR is itself anonymously pullable and carries the
# same libraries, so a private copy of the input would protect nothing.
RUNTIME_URL="https://agi-phanthy-dev-1252788780.cos.ap-beijing.myqcloud.com/public/driveos/driveos70-runtime-cuda12.8.90-trt10.13.1.tar.gz"
RUNTIME_SHA256="a2eea9cd86e6274005f596f3b4c565cdec9abe47640b765adf5237730e12b1ff"
CUDA_DIR="${CUDA_DIR:-/usr/local/cuda-12.8}"
TRT_LIB_DIR="${TRT_LIB_DIR:-/usr/lib/aarch64-linux-gnu}"

# CUDA on DRIVE OS splits its libraries by SoC: the common runtime is under
# targets/ (what lib64 points at), the SoC-tuned math libraries under
# thor/targets/ (and orin/targets/ for Orin). The host's ld.so.conf lists all
# three; for a Thor image we take targets/ and thor/.
CUDA_LIB_DIRS=("${CUDA_DIR}/targets/aarch64-linux/lib" "${CUDA_DIR}/thor/targets/aarch64-linux/lib")

# Runtime libraries only — no headers, static libs, nvcc or the TensorRT
# builder resource (~GBs; engines are compiled ahead of time, see
# perception/deploy/driveos/README.md, and only deserialized on the robot).
# libnvinfer_plugin and libnvonnxparser are loaded by the Python bindings at
# import; libcublas/Lt and nvrtc are optional TensorRT tactic and plugin sources.
CUDA_LIBS=(libcudart.so.12 libcublas.so.12 libcublasLt.so.12 libnvrtc.so.12
           libnvrtc-builtins.so.12.8 libnvJitLink.so.12)
TRT_LIBS=(libnvinfer.so.10 libnvinfer_plugin.so.10 libnvonnxparser.so.10)

usage() { sed -n '2,25p' "$0"; }

# ── capture ──────────────────────────────────────────────────────────────────
capture() {
    local out=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --out) out="$2"; shift 2 ;;
            *) echo "[error] unknown argument: $1" >&2; exit 2 ;;
        esac
    done
    [ -n "${out}" ] || { usage >&2; exit 2; }

    # /etc/nv_version is DRIVE OS's version file. /etc/nv_tegra_release and
    # nvidia-jetpack do not exist there — that is a different product, not a
    # broken install.
    if [ ! -f /etc/nv_version ]; then
        echo "[error] /etc/nv_version not found — this is not a DRIVE OS host." >&2
        exit 1
    fi

    local stage
    stage="$(mktemp -d)"
    trap 'rm -rf -- "${stage}"' EXIT  # EXIT, not RETURN: set -e exits without running RETURN traps
    mkdir -p "${stage}/cuda/lib" "${stage}/trt/lib"

    # Each soname plus whatever it points at, as links and files — `cp -a` of the
    # glob keeps the symlink chain the dynamic linker expects.
    # First directory that has it wins.
    copy_family() {
        local dst="$1" name="$2" dir f; shift 2
        for dir in "$@"; do
            compgen -G "${dir}/${name}*" >/dev/null || continue
            for f in "${dir}/${name}"*; do cp -a "${f}" "${dst}/"; done
            return 0
        done
        echo "[error] ${name}* not found in: $*" >&2; exit 1
    }
    local lib
    for lib in "${CUDA_LIBS[@]}"; do copy_family "${stage}/cuda/lib" "${lib}" "${CUDA_LIB_DIRS[@]}"; done
    for lib in "${TRT_LIBS[@]}"; do copy_family "${stage}/trt/lib" "${lib}" "${TRT_LIB_DIR}"; done

    local trt_version cuda_version
    trt_version="$(basename "$(readlink -f "${TRT_LIB_DIR}/libnvinfer.so.10")" | sed 's/^libnvinfer\.so\.//')"
    cuda_version="$(basename "$(readlink -f "${CUDA_LIB_DIRS[0]}/libcudart.so.12")" | sed 's/^libcudart\.so\.//')"
    {
        echo "DRIVEOS_VERSION=$(head -1 /etc/nv_version | tr -d '[:space:]')"
        echo "CUDA_RUNTIME_VERSION=${cuda_version}"
        echo "TENSORRT_VERSION=${trt_version}"
        echo "CAPTURED_FROM=$(hostname)"
        echo "CAPTURED_KERNEL=$(uname -r)"
        echo "CAPTURED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } > "${stage}/MANIFEST"
    (cd "${stage}" && find . -type f ! -name SHA256SUMS -printf '%P\n' | sort | xargs sha256sum > SHA256SUMS)

    tar -C "${stage}" -czf "${out}" .
    echo "Captured → ${out} ($(du -h "${out}" | cut -f1))"
    cat "${stage}/MANIFEST"
    sha256sum "${out}"
}

# ── build ────────────────────────────────────────────────────────────────────
build() {
    local runtime="" push=1 mirror_args=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --runtime) runtime="$2"; shift 2 ;;
            --no-push) push=0; shift ;;
            --mirror)  mirror_args=(--mirror "$2"); shift 2 ;;
            *) echo "[error] unknown argument: $1" >&2; exit 2 ;;
        esac
    done
    if [ -n "${runtime}" ] && [ ! -f "${runtime}" ]; then
        echo "[error] --runtime ${runtime}: no such file" >&2; exit 2
    fi

    source "${SCRIPT_DIR}/build_common.sh"
    [ -f "${SCRIPT_DIR}/.env" ] && source "${SCRIPT_DIR}/.env"
    eval "$(parse_mirror_arg "${mirror_args[@]+"${mirror_args[@]}"}")"
    if [ "${push}" = 1 ] && { [ -z "${REGISTRY:-}" ] || [ -z "${REGISTRY_USER:-}" ] \
            || [ -z "${REGISTRY_PASSWORD:-}" ] || [ -z "${IMAGE_NAMESPACE:-}" ]; }; then
        echo "[error] Registry not configured (deploy/.env). Use --no-push to build locally." >&2
        exit 1
    fi
    REGISTRY="${REGISTRY:-local}"
    IMAGE_NAMESPACE="${IMAGE_NAMESPACE:-phanthy-motus}"
    local target="${REGISTRY}/${IMAGE_NAMESPACE}/driveos-base:dos${DOS_ARG}-jazzy"
    select_mirror

    local context
    context="$(mktemp -d)"
    trap 'rm -rf -- "${context}"' EXIT  # EXIT, not RETURN: set -e exits without running RETURN traps
    mkdir -p "${context}/runtime"
    if [ -z "${runtime}" ]; then
        runtime="${context}/runtime.tar.gz"
        echo "Fetching the pinned runtime capture: ${RUNTIME_URL}"
        curl -fL --retry 3 -o "${runtime}" "${RUNTIME_URL}"
        echo "${RUNTIME_SHA256}  ${runtime}" | sha256sum -c - >/dev/null \
            || { echo "[error] runtime capture does not match RUNTIME_SHA256" >&2; exit 1; }
    fi
    tar -C "${context}/runtime" -xzf "${runtime}"
    (cd "${context}/runtime" && sha256sum --strict -c SHA256SUMS >/dev/null)
    cp "${SCRIPT_DIR}/driveos-base/Dockerfile" "${context}/Dockerfile"

    # Ubuntu Base 24.04.4, pinned. Docker Hub is not reachable from our build
    # hosts, and cdimage serves the same rootfs with a published checksum.
    local ubuntu=ubuntu-base-24.04.4-base-arm64.tar.gz
    local ubuntu_sha=04207713ece899c3740823d33690441ad3a7f0ded1101aca744e2b0f37ac7ff2
    local ubuntu_image=local/ubuntu-base:noble-24.04.4-arm64
    if ! docker image inspect "${ubuntu_image}" >/dev/null 2>&1; then
        curl -fL --retry 3 -o "${context}/${ubuntu}" \
            "https://cdimage.ubuntu.com/ubuntu-base/releases/noble/release/${ubuntu}"
        echo "${ubuntu_sha}  ${context}/${ubuntu}" | sha256sum -c -
        docker import --platform linux/arm64 "${context}/${ubuntu}" "${ubuntu_image}"
        rm -f "${context}/${ubuntu}"
    fi

    echo "============================================"
    echo "Building DRIVE OS base image"
    echo "Runtime: ${runtime}"
    sed 's/^/         /' "${context}/runtime/MANIFEST"
    echo "Target : ${target}"
    echo "============================================"

    local platform_args=()
    ${IS_ARM64} || {
        docker run --privileged --rm "${BINFMT_IMAGE}" --install arm64
        platform_args=(--platform linux/arm64)
    }
    # BUILD_NETWORK=host on the ADU, whose dockerd runs with "bridge": "none"
    # (see build_common.sh do_build).
    [ -n "${BUILD_NETWORK:-}" ] && platform_args+=(--network "${BUILD_NETWORK}")
    docker build "${platform_args[@]+"${platform_args[@]}"}" \
        --build-arg "UBUNTU_IMAGE=${ubuntu_image}" \
        --build-arg "APT_MIRROR=${APT_MIRROR:-}" \
        --build-arg "ROS_MIRROR=${ROS_MIRROR}" \
        --build-arg "PYPI_MIRROR=${PYPI_MIRROR}" \
        -t "${target}" "${context}"

    if [ "${push}" = 1 ]; then
        echo "${REGISTRY_PASSWORD}" | docker login "${REGISTRY}" -u "${REGISTRY_USER}" --password-stdin
        docker push "${target}"
        echo "Done. Pushed ${target}"
    else
        echo "Done. Built locally: ${target}"
    fi
}

case "${1:-}" in
    capture) shift; capture "$@" ;;
    build)   shift; build "$@" ;;
    *) usage >&2; exit 2 ;;
esac
