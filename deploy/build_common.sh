#!/usr/bin/env bash
# build_common.sh — 构建脚本公共函数（平台检测 + 镜像源选择 + docker build 封装）
#
# 使用方式：在各 build 脚本中 source 本文件
#   source "${SCRIPT_DIR}/build_common.sh"

# ── 平台检测 ──────────────────────────────────────────────────────────
ARCH="$(uname -m)"
IS_ARM64=false
[[ "${ARCH}" == "aarch64" || "${ARCH}" == "arm64" ]] && IS_ARM64=true

# ── 镜像源选择 ────────────────────────────────────────────────────────
# 通过 --mirror 参数或 MIRROR 环境变量或交互式选择
select_mirror() {
    local mirror="${MIRROR:-}"

    if [ -z "${mirror}" ]; then
        echo ""
        echo "Select mirror / 选择镜像源:"
        echo "  1) tencent  — 腾讯云（VPC 内网）"
        echo "  2) tuna     — 清华 TUNA（公网）"
        echo "  3) none     — 官方源（海外 / 裸连）"
        printf "Choice [1/2/3] (default: 2): "
        read -r choice </dev/tty || choice=""
        case "${choice}" in
            1) mirror="tencent" ;;
            3) mirror="none" ;;
            *) mirror="tuna" ;;
        esac
    fi

    case "${mirror}" in
        tencent)
            PYPI_MIRROR="https://mirrors.tencentyun.com/pypi/simple/"
            APT_MIRROR="mirrors.tencentyun.com"
            ROS_MIRROR="http://packages.ros.org/ros2/ubuntu"
            BINFMT_IMAGE="mirror.ccs.tencentyun.com/tonistiigi/binfmt"
            ;;
        tuna)
            PYPI_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple/"
            APT_MIRROR="mirrors.tuna.tsinghua.edu.cn"
            ROS_MIRROR="https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu"
            BINFMT_IMAGE="docker.io/tonistiigi/binfmt"
            ;;
        none|*)
            PYPI_MIRROR="https://pypi.org/simple/"
            APT_MIRROR=""
            ROS_MIRROR="http://packages.ros.org/ros2/ubuntu"
            BINFMT_IMAGE="docker.io/tonistiigi/binfmt"
            ;;
    esac

    export MIRROR="${mirror}" PYPI_MIRROR APT_MIRROR ROS_MIRROR BINFMT_IMAGE
    echo "Mirror: ${mirror} | PyPI: ${PYPI_MIRROR}"
    echo ""
}

# ── Docker build 封装 ─────────────────────────────────────────────────
# do_build <dockerfile> <context> <full_image> [extra_build_arg...]
#
# ARM64 原生: docker build（无 buildx，无 binfmt）
# x86_64:     docker buildx build --platform linux/arm64（交叉编译）
#
# 使用 PUSH_ENABLED 环境变量控制是否推送（默认 true）
#
# EXTRA_BUILD_FLAGS（可选，bash 数组）原样追加到 docker build 上。给仓库外的调用方
# 用：phanthymotus-modelhub 的 build_modelhub.sh source 这个文件，用它传
# `--build-context phanthymotus=<检出>`，从这里拷 logsafe / model_downloader 而不是
# 另存一份。
do_build() {
    local dockerfile="$1"; shift
    local context="$1"; shift
    local full_image="$1"; shift

    local build_args=(
        --build-arg "PYPI_MIRROR=${PYPI_MIRROR}"
        --build-arg "APT_MIRROR=${APT_MIRROR:-}"
        --build-arg "ROS_MIRROR=${ROS_MIRROR}"
    )
    while [[ $# -gt 0 ]]; do
        build_args+=(--build-arg "$1"); shift
    done
    # set -u 下空数组展开会报 unbound，用 ${a[@]+...} 兜住
    build_args+=(${EXTRA_BUILD_FLAGS[@]+"${EXTRA_BUILD_FLAGS[@]}"})
    # BUILD_NETWORK=host：构建容器用宿主网络。智元 A3 的 ADU（DRIVE OS）的 dockerd 配了
    # "bridge": "none"，默认网络下 RUN apt-get / pip 一个包都取不到。其他机器不用设。
    [ -n "${BUILD_NETWORK:-}" ] && build_args+=(--network "${BUILD_NETWORK}")

    if ${IS_ARM64}; then
        echo "[native ARM64] docker build"
        docker build \
            --file "${dockerfile}" \
            "${build_args[@]}" \
            --tag "${full_image}" \
            "${context}"
    else
        echo "[cross-compile x86→ARM64] docker buildx build"
        docker run --privileged --rm "${BINFMT_IMAGE}" --install arm64
        local output_flag="--push"
        if [ "${PUSH_ENABLED:-true}" = "false" ]; then
            output_flag="--output=type=docker"
        fi
        docker buildx build \
            --builder default \
            --platform linux/arm64 \
            --file "${dockerfile}" \
            "${build_args[@]}" \
            --tag "${full_image}" \
            ${output_flag} \
            "${context}"
    fi
}

# ── Push（原生构建后手动 push；buildx --push 已含） ────────────────────
do_push() {
    local full_image="$1"
    if ${IS_ARM64}; then
        docker push "${full_image}"
    fi
}

# ── 解析 --mirror 参数（从 $@ 中提取并移除） ──────────────────────────
# 用法: eval "$(parse_mirror_arg "$@")"
# 设置 MIRROR 变量并输出剩余参数赋值
parse_mirror_arg() {
    local remaining=()
    local _mirror=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --mirror) _mirror="$2"; shift 2 ;;
            *) remaining+=("$1"); shift ;;
        esac
    done
    # 输出赋值语句供 eval 执行
    if [ -n "${_mirror}" ]; then
        printf 'MIRROR=%q; ' "${_mirror}"
    fi
    if [ ${#remaining[@]} -gt 0 ]; then
        printf 'set -- '
        printf '%q ' "${remaining[@]}"
    else
        printf 'set --'
    fi
    echo ""
}

# ── JetPack 线 ────────────────────────────────────────────────────────
# jetpack_vars <5.11|6.1|7.1|7.2> —— 把一条 JetPack 线的构建期事实解析出来，设置：
#   JP_ARG    传给 Dockerfile 的 JP_VERSION build arg（511 / 61 / 71 / 72），它同时选定
#             base 镜像，并在镜像内解析出 numpy pin 与 sherpa wheel
#             （见 perception/Dockerfile.jetson 的 /etc/jetpack.env）
#   ACC_ARCH  resource-center 的过滤依据（大版本粒度，见 resource-center/lib/arch.ts）：
#             机器上报自己的 JetPack 线，跑不了的镜像就不会出现在驱动市场里
#
# build_perception.sh 与 build_actucore.sh 此前各带一份逐字节相同的 case 块。
# 新增一条 JetPack 线时改这里一处即可，不必记得还有另一个脚本。
jetpack_vars() {
    case "$1" in
        5.11) JP_ARG=511; ACC_ARCH="jetson-jp5" ;;
        6.1)  JP_ARG=61;  ACC_ARCH="jetson-jp6" ;;
        # 7.1 和 7.2 登记的 ACC_ARCH 相同：resource-center 只存大版本（注册时也会把
        # jetson-jp7.1 折叠成 jetson-jp7）。但两条线的驱动 CUDA 不同（R38 是 13.0，
        # R39 是 13.2），Jetson 的 CUDA 没有前向兼容 —— 7.2 的镜像装到 7.1 上跑不起来。
        # 小版本靠镜像 tag 后缀 -jetson-jp7.1 / -jetson-jp7.2 区分：agent-core 的
        # hostarch.py 按驱动大版本上报 jetson-jp7.1 / jetson-jp7.2，resource-center 的
        # minorMatches / keepBestMinorLine 拿它和 tag 后缀比（只给 <= 主机小版本、
        # 其中最高的那一条线）。所以这里不用、也不该写小版本。
        7.1)  JP_ARG=71;  ACC_ARCH="jetson-jp7" ;;
        7.2)  JP_ARG=72;  ACC_ARCH="jetson-jp7" ;;
        *)
            echo "Unknown JetPack version: $1 (support: 5.11, 6.1, 7.1, 7.2)" >&2
            return 1
            ;;
    esac
    export JP_ARG ACC_ARCH
}

# ── DRIVE OS 线 ───────────────────────────────────────────────────────
# driveos_vars <7.0> —— NVIDIA DRIVE OS 上的 Thor（智元 A3 的 ADU）。不是 JetPack：
# Ubuntu 24.04 / Python 3.12 / ROS Jazzy / CUDA 12.8 / TensorRT 10.13，和 JetPack 7 的
# Thor（CUDA 13.x）是两套系统，镜像互不兼容，所以单独一条线、单独的 base 和 Dockerfile
# （JetPack 线的 Dockerfile.jetson 到处写着 Humble 和 cp38/cp310，硬塞进去只会让两边都难读）。
# 设置：
#   DOS_ARG     DRIVE OS 版本号去掉点（70）
#   DOS_BASE_TAG  perception 用的 driveos-base tag（actucore 只跑远端 provider，留在 r1）。r2 起带 cuDNN/cuFFT，sherpa 和人脸的
#               onnxruntime 才能走 CUDA（deploy/prepare_driveos_base.sh）；r1 就是
#               dos70-jazzy，旧镜像照旧能复现
#   ACC_ARCH    resource-center 的过滤依据，driveos-7（见 resource-center/lib/arch.ts，
#               agent-core 在 6.1-tegra 内核上上报同一个值，见 agent-core/src/hostarch.py）
#   TAG_SUFFIX  镜像 tag 后缀，driveos7.0 —— 和 -jetson-jp7.1 一样带小版本，留给以后分线
driveos_vars() {
    case "$1" in
        7.0) DOS_ARG=70; DOS_BASE_TAG="dos70-jazzy-r2"; ACC_ARCH="driveos-7"; TAG_SUFFIX="driveos7.0" ;;
        *)
            echo "Unknown DRIVE OS version: $1 (support: 7.0)" >&2
            return 1
            ;;
    esac
    export DOS_ARG DOS_BASE_TAG ACC_ARCH TAG_SUFFIX
}
