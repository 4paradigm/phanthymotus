#!/usr/bin/env bash
# build_perception.sh — 构建 perception-stack（感知层）镜像并推送
#
# 只有 Jetson GPU 版：感知栈跑在 Jetson 上，之前的 cpu 变体产出的镜像没人部署，
# 而且已经 build 不过了。
#
# Usage:
#   ./build_perception.sh                          # JetPack 5.11（默认），交互选源
#   ./build_perception.sh --jp-version 6.1         # JetPack 6.1
#   ./build_perception.sh --jp-version 7.1         # JetPack 7.1（Thor，Ubuntu 24.04 / ROS Jazzy / CUDA 13.0）
#   ./build_perception.sh --driveos-version 7.0    # DRIVE OS 7（智元 A3 的 ADU，Thor）
#   ./build_perception.sh --mirror tuna
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${SCRIPT_DIR}/build_common.sh"

ENV_FILE="${SCRIPT_DIR}/.env"
if [ -f "${ENV_FILE}" ]; then
    source "${ENV_FILE}"
fi

eval "$(parse_mirror_arg "$@")"

# ── 解析参数 ─────────────────────────────────────────────────────────
JP_VERSION="5.11"
DRIVEOS_VERSION=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --jp-version) JP_VERSION="$2"; shift 2 ;;
        # DRIVE OS 线（智元 A3 的 ADU）。和 --jp-version 互斥：给了它就不再是 Jetson 构建
        --driveos-version) DRIVEOS_VERSION="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

RESOURCE_CENTER_URL="${RESOURCE_CENTER_URL:-https://motus.phanthy.com}"

# If registry not configured, build locally only
PUSH_ENABLED=true
if [ -z "${REGISTRY:-}" ] || [ -z "${REGISTRY_USER:-}" ] || [ -z "${REGISTRY_PASSWORD:-}" ] || [ -z "${IMAGE_NAMESPACE:-}" ]; then
    echo "[info] Registry not configured — building locally only (no push)."
    PUSH_ENABLED=false
    REGISTRY="${REGISTRY:-local}"
    IMAGE_NAMESPACE="${IMAGE_NAMESPACE:-phanthy-motus}"
fi

DATE="$(date +%y%m%d)"
COMMIT="$(git -C "${REPO_ROOT}" rev-parse --short=7 HEAD)"

# ── GPU 平台专用：感知栈跑在 Jetson / DRIVE OS 上，没有 CPU 变体 ──────
BUILD_CONTEXT="${REPO_ROOT}"
BUILD_ARGS=()
BASE_REGISTRY="${BASE_REGISTRY:-bj-warehouse.tencentcloudcr.com}"
BASE_NAMESPACE="${BASE_NAMESPACE:-phanthy-motus}"
if [ -n "${DRIVEOS_VERSION}" ]; then
    # DRIVE OS 线：Dockerfile.jazzy（LINE=driveos），FROM driveos-base（deploy/prepare_driveos_base.sh）。
    # base 和 build_actucore.sh 一样从真实仓库拉，与「推不推」无关 —— TCR 允许匿名拉取。
    driveos_vars "${DRIVEOS_VERSION}" || exit 1
    DOCKERFILE="${REPO_ROOT}/perception/Dockerfile.jazzy"
    BUILD_ARGS+=("LINE=driveos")
    TAG="release.${DATE}.${COMMIT}-${TAG_SUFFIX}"
    LINE="DRIVE OS ${DRIVEOS_VERSION}"
    BUILD_ARGS+=("BASE_IMAGE=${BASE_IMAGE_OVERRIDE:-${BASE_REGISTRY}/${BASE_NAMESPACE}/driveos-base:${DOS_BASE_TAG}}")
elif [ "${JP_VERSION}" = "7.1" ]; then
    # JetPack 7.1 线（L4T R38.x，Ubuntu 24.04 / Python 3.12 / ROS 2 Jazzy / CUDA 13.0 /
    # TensorRT 10.13）：和 DRIVE OS 同一份 Dockerfile.jazzy（LINE=jp71），FROM
    # jetson-base:jp71-jazzy（deploy/prepare_jp71_base.sh）。不塞进 Dockerfile.jetson
    # （后者是 Humble + cp38/cp310）。
    jetpack_vars "${JP_VERSION}" || exit 1
    JP71_BASE_TAG="${JP71_BASE_TAG:-jp71-jazzy}"
    DOCKERFILE="${REPO_ROOT}/perception/Dockerfile.jazzy"
    BUILD_ARGS+=("LINE=jp71")
    TAG="release.${DATE}.${COMMIT}-jetson-jp${JP_VERSION}"
    LINE="JetPack ${JP_VERSION}"
    BUILD_ARGS+=("BASE_IMAGE=${BASE_IMAGE_OVERRIDE:-${BASE_REGISTRY}/${BASE_NAMESPACE}/jetson-base:${JP71_BASE_TAG}}")
else
    DOCKERFILE="${REPO_ROOT}/perception/Dockerfile.jetson"
    TAG="release.${DATE}.${COMMIT}-jetson-jp${JP_VERSION}"
    LINE="JetPack ${JP_VERSION}"
    # ── 根据 jp_version 选择 base image  ────────────────────────
    # 表在 build_common.sh 的 jetpack_vars 里，build_actucore.sh 共用同一份。
    jetpack_vars "${JP_VERSION}" || exit 1
    BUILD_ARGS+=("JP_VERSION=${JP_ARG}")
fi

# 两条线的 base 都只有 arm64
CPU_ARCH="arm64"

FULL_IMAGE="${REGISTRY}/${IMAGE_NAMESPACE}/perception:${TAG}"

echo "============================================"
echo "Building perception-stack image"
echo "Line   : ${LINE}"
echo "Image  : ${FULL_IMAGE}"
echo "Arch   : ${ARCH} (native=${IS_ARM64})"
echo "Runs on: ${ACC_ARCH} / ${CPU_ARCH}"
echo "Push   : ${PUSH_ENABLED}"
echo "============================================"

if ${PUSH_ENABLED}; then
    echo "${REGISTRY_PASSWORD}" | docker login "${REGISTRY}" -u "${REGISTRY_USER}" --password-stdin
fi

select_mirror

if [ "${DOCKERFILE}" = "${REPO_ROOT}/perception/Dockerfile.jetson" ]; then
    # perception/Dockerfile.jetson uses BuildKit cache/bind mounts; scope
    # DOCKER_BUILDKIT=1 to this command so it does not leak into the shell.
    DOCKER_BUILDKIT=1 do_build "${DOCKERFILE}" "${BUILD_CONTEXT}" "${FULL_IMAGE}" "${BUILD_ARGS[@]}"
else
    do_build "${DOCKERFILE}" "${BUILD_CONTEXT}" "${FULL_IMAGE}" "${BUILD_ARGS[@]}"
fi

if ${PUSH_ENABLED}; then
    do_push "${FULL_IMAGE}"
    echo ""
    echo "Done. Image pushed: ${FULL_IMAGE}"
else
    echo ""
    echo "Done. Image built locally: ${FULL_IMAGE}"
fi

# ── 注册到 resource-center（可选）────────────────────────────────────────────
if ${PUSH_ENABLED} && [ -n "${RESOURCE_CENTER_API_KEY:-}" ]; then
    # Ask only if there is a terminal to ask on; otherwise sync (the key being
    # set is the opt-in). Test by opening /dev/tty, not with `[ -e ]`: the device
    # node exists in any container, but opening it without a controlling
    # terminal fails with ENXIO — which under `set -e` aborted the whole script
    # here, reporting a successful build as failed.
    SYNC_CONFIRM="y"
    if { : >/dev/tty; } 2>/dev/null; then
        printf "Sync to resource-center (%s)? [Y/n]: " "${RESOURCE_CENTER_URL}" >/dev/tty
        read -r SYNC_CONFIRM </dev/tty || SYNC_CONFIRM="y"
    fi
    if [[ ! "${SYNC_CONFIRM}" =~ ^[Nn] ]]; then
        echo "Registering image to resource-center (${RESOURCE_CENTER_URL})..."
        # cards 与 perception/plugins/*.py 里各自的 TOOLS 声明手动保持一致 —— name 用
        # 插件的 PREFIX（resource-center 会把这个字符串原样显示在镜像详情页上），type
        # 用 TOOLS[0]["type"] —— 不是清一色 processor：barcode 是 actuator（一个输入口、
        # 没有输出口），照抄上一行会让它在资源中心显示成错的形状。列进来的都是
        # config.yaml 里 enabled 默认为 true 的插件。新增插件时别忘了在这里补一行。
        HTTP_STATUS=$(curl -s -o /tmp/rc_register_resp.json -w "%{http_code}" \
            -X POST "${RESOURCE_CENTER_URL}/api/admin/register" \
            -H "Content-Type: application/json" \
            -H "x-api-key: ${RESOURCE_CENTER_API_KEY}" \
            -d "{
                \"imageRef\": \"${FULL_IMAGE}\",
                \"registryImage\": \"perception\",
                \"tag\": \"${TAG}\",
                \"category\": \"perception\",
                \"acc_arch\": \"${ACC_ARCH}\",
                \"cpu_arch\": \"${CPU_ARCH}\",
                \"name\": \"Perception Stack\",
                \"description\": \"感知套件 — 语音：ASR 语音识别 + TTS 语音合成 + VAD 静音检测 + 唤醒词检测；视觉：物体检测 + 单目深度 + OCR 文字识别 + 人脸识别 + 二维码条码扫码。视觉与本地语音模型跑 TensorRT\",
                \"cards\": [
                    {\"name\": \"asr\", \"type\": \"processor\"},
                    {\"name\": \"tts\", \"type\": \"processor\"},
                    {\"name\": \"vop\", \"type\": \"processor\"},
                    {\"name\": \"visual_depth\", \"type\": \"processor\"},
                    {\"name\": \"ocr\", \"type\": \"processor\"},
                    {\"name\": \"face_recognition\", \"type\": \"processor\"},
                    {\"name\": \"soundevent\", \"type\": \"processor\"},
                    {\"name\": \"barcode\", \"type\": \"actuator\"},
                    {\"name\": \"aruco\", \"type\": \"processor\"},
                    {\"name\": \"phanthy_music\", \"type\": \"actuator\"},
                    {\"name\": \"audio_mixer\", \"type\": \"processor\"}
                ]
            }")

        if [ "${HTTP_STATUS}" = "200" ] || [ "${HTTP_STATUS}" = "201" ]; then
            echo "Registered: $(cat /tmp/rc_register_resp.json)"
        else
            echo "Warning: registration failed (HTTP ${HTTP_STATUS}): $(cat /tmp/rc_register_resp.json)"
        fi
    else
        echo "跳过同步。"
    fi
fi
