#!/usr/bin/env bash
# prepare_jp71_base.sh — build jetson-base:jp71-jazzy and push it to TCR
#
# The base image for the NVIDIA JetPack 7.1 line (L4T R38.x, Jetson Thor,
# Ubuntu 24.04, Python 3.12, ROS 2 Jazzy, CUDA 13.0, cuDNN 9, TensorRT 10.x).
# Plays the same role jetson-base:jp*-torch plays for JetPack 5/6 and
# driveos-base:dos70-jazzy-r2 plays for DRIVE OS 7: perception and actucore
# build FROM it via `build_perception.sh / build_actucore.sh --jp-version 7.1`.
# Contents and rationale: deploy/jp71-base/Dockerfile.
#
# Two steps, which may run on two machines (or the same Thor host):
#
#   1. capture — on any JetPack 7.1 (L4T R38.x) host. Read-only: packs the
#      host's Tegra CUDA 13.0 runtime, cuDNN 9, TensorRT 10.x libraries (and,
#      when installed, cp312 python3-libnvinfer bindings) into a tarball with
#      a sha256 manifest.
#
#        ./prepare_jp71_base.sh capture --out /tmp/jp71-runtime.tar.gz
#
#   2. build — on a build host with registry credentials (deploy/.env), e.g.
#      an arm64 host or x86_64 host (cross-builds arm64 through qemu).
#
#        ./prepare_jp71_base.sh build --runtime /tmp/jp71-runtime.tar.gz \
#            [--tag jp71-jazzy] [--trt-bindings <pip-spec>] \
#            [--no-push] [--mirror tuna|tencent|none]
#
# REQUIRED FOR REPRODUCIBILITY: archive the capture tarball on COS beside the
# base image (`public/jetson-base/jp71/jp71-runtime.tar.gz`) immediately after
# capture — it is the base image's only input not available on the internet.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

JP_ARG=71
DEFAULT_BASE_TAG="jp71-jazzy"

usage() { sed -n '2,28p' "$0"; }

# ── capture ──────────────────────────────────────────────────────────────────
capture() {
    local out="" capture_trt_py=1
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --out) out="$2"; shift 2 ;;
            --skip-trt-python) capture_trt_py=0; shift ;;
            *) echo "[error] unknown argument: $1" >&2; exit 2 ;;
        esac
    done
    [ -n "${out}" ] || { usage >&2; exit 2; }

    if [ ! -f /etc/nv_tegra_release ]; then
        echo "[error] /etc/nv_tegra_release not found — this is not a JetPack L4T host." >&2
        exit 1
    fi
    local l4t_line l4t_major
    l4t_line="$(head -1 /etc/nv_tegra_release | tr -s ' ')"
    l4t_major="$(printf '%s\n' "${l4t_line}" | sed -n 's/^# *R\([0-9][0-9]*\).*/\1/p')"
    if [ "${l4t_major}" != "38" ] && [ "${ALLOW_NON_R38:-0}" != "1" ]; then
        echo "[error] Expected L4T R38.x (JetPack 7.1), found: ${l4t_line}" >&2
        echo "        Set ALLOW_NON_R38=1 to override if capturing a compatible L4T release." >&2
        exit 1
    fi

    # Locate CUDA 13.0 root (or user-specified CUDA_DIR)
    local cuda_dir="${CUDA_DIR:-}"
    if [ -z "${cuda_dir}" ]; then
        for cand in /usr/local/cuda-13.0 /usr/local/cuda-13 /usr/local/cuda; do
            if [ -d "${cand}" ]; then
                cuda_dir="${cand}"
                break
            fi
        done
    fi
    if [ -z "${cuda_dir}" ] || [ ! -d "${cuda_dir}" ]; then
        echo "[error] CUDA directory not found (tried /usr/local/cuda-13.0, /usr/local/cuda). Set CUDA_DIR." >&2
        exit 1
    fi

    local trt_lib_dir="${TRT_LIB_DIR:-/usr/lib/aarch64-linux-gnu}"
    local cuda_lib_dirs=(
        "${cuda_dir}/targets/sbsa-linux/lib"
        "${cuda_dir}/targets/aarch64-linux/lib"
        "${cuda_dir}/lib64"
        "${trt_lib_dir}"
    )

    # Runtime libraries only — no headers, static libs, nvcc or the TensorRT
    # builder resource (~GBs; engines are compiled ahead of time with
    # perception/tools/build_engine.py and only deserialized on the robot).
    local cuda_libs_required=(
        libcudart.so.13
        libcublas.so.13
        libcublasLt.so.13
        libnvrtc.so.13
        libnvJitLink.so.13
    )
    local trt_libs_required=(
        libnvinfer.so.10
        libnvinfer_plugin.so.10
        libnvonnxparser.so.10
    )

    local stage
    stage="$(mktemp -d)"
    # EXIT, not RETURN: set -e exits without running RETURN traps. Expanded now
    # so `set -u` never fails after function exit.
    trap "rm -rf -- '${stage}'" EXIT
    mkdir -p "${stage}/cuda/lib" "${stage}/trt/lib"

    copy_family() {
        local dst="$1" name="$2" dir f; shift 2
        for dir in "$@"; do
            [ -d "${dir}" ] || continue
            compgen -G "${dir}/${name}*" >/dev/null || continue
            for f in "${dir}/${name}"*; do cp -a "${f}" "${dst}/"; done
            return 0
        done
        return 1
    }

    local lib
    for lib in "${cuda_libs_required[@]}"; do
        copy_family "${stage}/cuda/lib" "${lib}" "${cuda_lib_dirs[@]}" || {
            echo "[error] ${lib}* not found in: ${cuda_lib_dirs[*]}" >&2
            exit 1
        }
    done
    # nvrtc builtins (optional minor-versioned companion, e.g. libnvrtc-builtins.so.13.0)
    copy_family "${stage}/cuda/lib" "libnvrtc-builtins.so.13" "${cuda_lib_dirs[@]}" || true
    # cuFFT: CUDA 13.0 ships libcufft.so.12 (fall back to .11 if a BSP packages it)
    if ! copy_family "${stage}/cuda/lib" "libcufft.so.12" "${cuda_lib_dirs[@]}"; then
        copy_family "${stage}/cuda/lib" "libcufft.so.11" "${cuda_lib_dirs[@]}" || {
            echo "[error] libcufft.so.12* (or .11*) not found in: ${cuda_lib_dirs[*]}" >&2
            exit 1
        }
    fi

    for lib in "${trt_libs_required[@]}"; do
        copy_family "${stage}/trt/lib" "${lib}" "${trt_lib_dir}" "${cuda_lib_dirs[@]}" || {
            echo "[error] ${lib}* not found in: ${trt_lib_dir} ${cuda_lib_dirs[*]}" >&2
            exit 1
        }
    done

    # cuDNN 9: libcudnn.so.9 dlopens its sub-libraries (adv, cnn, ops, graph,
    # heuristic, engines_precompiled, engines_runtime_compiled) by name at first
    # use. Copy libcudnn.so.9* and every libcudnn_*.so.9* from the same directory.
    local cudnn_dir="" dir f
    for dir in "${trt_lib_dir}" "${cuda_lib_dirs[@]}"; do
        if [ -d "${dir}" ] && compgen -G "${dir}/libcudnn.so.9*" >/dev/null; then
            cudnn_dir="${dir}"
            break
        fi
    done
    if [ -z "${cudnn_dir}" ]; then
        echo "[error] libcudnn.so.9* not found in: ${trt_lib_dir} ${cuda_lib_dirs[*]}" >&2
        exit 1
    fi
    for f in "${cudnn_dir}"/libcudnn.so.9* "${cudnn_dir}"/libcudnn_*.so.9*; do
        [ -e "${f}" ] || [ -L "${f}" ] || continue
        cp -a "${f}" "${stage}/cuda/lib/"
    done

    # Optional: capture host's cp312 TensorRT Python bindings (python3-libnvinfer).
    # JetPack 7.1 runs Ubuntu 24.04 (Python 3.12), the exact same ABI as the base
    # image, so copying host bindings guarantees an exact match to libnvinfer.so.10.
    # Note: NVIDIA's deb ships tensorrt/tensorrt.so (no cpython-312 tag in filename)
    # under /usr/lib/python3.12/dist-packages/ (or /usr/lib/python3/dist-packages/).
    local has_host_trt_py=0
    if [ "${capture_trt_py}" = 1 ]; then
        local py_dist="" host_py_ver
        host_py_ver="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo "")"
        for cand in /usr/lib/python3.12/dist-packages /usr/lib/python3/dist-packages; do
            if [ "${cand}" = "/usr/lib/python3/dist-packages" ] && [ "${host_py_ver}" != "3.12" ]; then
                continue
            fi
            if [ -d "${cand}/tensorrt" ] && compgen -G "${cand}/tensorrt/*.so" >/dev/null; then
                py_dist="${cand}"
                break
            fi
        done
        if [ -n "${py_dist}" ]; then
            mkdir -p "${stage}/trt/py"
            cp -a "${py_dist}/tensorrt" "${stage}/trt/py/"
            find "${stage}/trt/py/tensorrt" -type d -name "__pycache__" -exec rm -rf {} +
            for extra in "${py_dist}"/tensorrt-*.dist-info "${py_dist}"/tensorrt-*.egg-info; do
                [ -e "${extra}" ] && cp -a "${extra}" "${stage}/trt/py/"
            done
            has_host_trt_py=1
        fi
    fi

    local trt_version cuda_version cudnn_version drv_version
    trt_version="$(basename "$(readlink -f "${stage}/trt/lib/libnvinfer.so.10")" | sed 's/^libnvinfer\.so\.//')"
    cuda_version="$(basename "$(readlink -f "${stage}/cuda/lib/libcudart.so.13")" | sed 's/^libcudart\.so\.//')"
    cudnn_version="$(basename "$(readlink -f "${stage}/cuda/lib/libcudnn.so.9")" | sed 's/^libcudnn\.so\.//')"
    drv_version="$(cat /sys/module/nvidia/version 2>/dev/null | tr -d '[:space:]' || echo unknown)"
    {
        echo "JP_VERSION=7.1"
        echo "L4T_RELEASE=${l4t_line}"
        echo "NVIDIA_DRIVER_VERSION=${drv_version}"
        echo "CUDA_RUNTIME_VERSION=${cuda_version}"
        echo "TENSORRT_VERSION=${trt_version}"
        echo "CUDNN_VERSION=${cudnn_version}"
        echo "HAS_HOST_TRT_PYTHON=${has_host_trt_py}"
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
    local runtime="" push=1 base_tag="${DEFAULT_BASE_TAG}" trt_bindings="" ubuntu_image="" mirror_args=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --runtime)      runtime="$2"; shift 2 ;;
            --tag)          base_tag="$2"; shift 2 ;;
            --trt-bindings) trt_bindings="$2"; shift 2 ;;
            --ubuntu-image) ubuntu_image="$2"; shift 2 ;;
            --no-push)      push=0; shift ;;
            --mirror)       mirror_args=(--mirror "$2"); shift 2 ;;
            *) echo "[error] unknown argument: $1" >&2; exit 2 ;;
        esac
    done
    [ -f "${runtime}" ] || { usage >&2; exit 2; }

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
    local target="${REGISTRY}/${IMAGE_NAMESPACE}/jetson-base:${base_tag}"
    select_mirror

    local context
    context="$(mktemp -d)"
    trap "rm -rf -- '${context}'" EXIT  # expanded now, see capture()
    mkdir -p "${context}/runtime"
    tar -C "${context}/runtime" -xzf "${runtime}"
    (cd "${context}/runtime" && sha256sum --strict -c SHA256SUMS >/dev/null)
    cp "${SCRIPT_DIR}/jp71-base/Dockerfile" "${context}/Dockerfile"

    # Ubuntu Base 24.04.4, pinned. Docker Hub is often unreachable from build
    # hosts, and cdimage serves the same rootfs with a published checksum.
    if [ -z "${ubuntu_image}" ]; then
        local ubuntu=ubuntu-base-24.04.4-base-arm64.tar.gz
        local ubuntu_sha=04207713ece899c3740823d33690441ad3a7f0ded1101aca744e2b0f37ac7ff2
        ubuntu_image=local/ubuntu-base:noble-24.04.4-arm64
        if ! docker image inspect "${ubuntu_image}" >/dev/null 2>&1; then
            curl -fL --retry 3 -o "${context}/${ubuntu}" \
                "https://cdimage.ubuntu.com/ubuntu-base/releases/noble/release/${ubuntu}"
            echo "${ubuntu_sha}  ${context}/${ubuntu}" | sha256sum -c -
            docker import --platform linux/arm64 "${context}/${ubuntu}" "${ubuntu_image}"
            rm -f "${context}/${ubuntu}"
        fi
    fi

    echo "============================================"
    echo "Building JetPack 7.1 base image"
    echo "Runtime: ${runtime}"
    sed 's/^/         /' "${context}/runtime/MANIFEST"
    echo "Target : ${target}"
    echo "============================================"

    local platform_args=()
    ${IS_ARM64} || {
        docker run --privileged --rm "${BINFMT_IMAGE}" --install arm64
        platform_args=(--platform linux/arm64)
    }
    [ -n "${BUILD_NETWORK:-}" ] && platform_args+=(--network "${BUILD_NETWORK}")

    local extra_args=()
    [ -n "${trt_bindings}" ] && extra_args+=(--build-arg "TRT_BINDINGS_SPEC=${trt_bindings}")
    [ -n "${ROS_KEY_URL:-}" ] && extra_args+=(--build-arg "ROS_KEY_URL=${ROS_KEY_URL}")

    # deploy/jp71-base/Dockerfile uses `RUN --mount=type=bind`, which requires
    # BuildKit even on older Docker daemons where DOCKER_BUILDKIT defaults to 0.
    DOCKER_BUILDKIT=1 docker build "${platform_args[@]+"${platform_args[@]}"}" \
        --build-arg "UBUNTU_IMAGE=${ubuntu_image}" \
        --build-arg "APT_MIRROR=${APT_MIRROR:-}" \
        --build-arg "ROS_MIRROR=${ROS_MIRROR}" \
        --build-arg "PYPI_MIRROR=${PYPI_MIRROR}" \
        "${extra_args[@]+"${extra_args[@]}"}" \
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
