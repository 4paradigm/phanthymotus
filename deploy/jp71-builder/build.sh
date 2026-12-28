#!/usr/bin/env bash
# build.sh — recipes for JetPack 7.1 (Thor, CUDA 13.0, sm_110, cp312) native
# artefacts, executed inside the jp71-builder image (see Dockerfile beside this
# file).
#
#   build.sh ort     <work dir>   onnxruntime-gpu wheel (CUDA 13.0, cuDNN 9, sm_110)
#   build.sh sherpa  <work dir>   sherpa-onnx 1.13.6+cuda wheel linked against that ORT
#   build.sh whisper <work dir>   ggml + libwhisper + whisper_turbo_worker (jp71 runtime)
#
# <work dir> is a host directory mounted at /w; sources are cloned into it and
# wheels/binaries land under it. Each recipe prints exact byte sizes and SHA256
# hashes — upload to COS, re-download to verify, and pin the *downloaded* hashes:
#   ort, sherpa  → perception/deploy/jp71/requirements.cuda.lock
#   whisper      → perception/utils/install_whisper_turbo.py (JP71_RUNTIME)
#
# Optional env overrides:
#   JP71_BUILDER_IMAGE   builder image tag (default: local/jp71-builder:jp71)
#   MAX_JOBS             parallel compile jobs (default: 8)
#   CUDA_VERSION         CUDA version passed to ORT build.sh (default: 13.0)
#   CUDA_HOME            CUDA toolkit path inside builder (default: /usr/local/cuda-13.0)
#   CUDA_ARCH            CMAKE_CUDA_ARCHITECTURES (default: 110 for Thor on CUDA 13)
#   ORT_TAG              onnxruntime git tag (default: v1.23.2; try v1.24.x if CUDA 13 needs it)
#   SHERPA_TAG           sherpa-onnx git tag (default: v1.13.6)
set -euo pipefail

RECIPE=${1:?recipe: ort | sherpa | whisper}
WORK=$(realpath -m "${2:?work dir}")
IMAGE=${JP71_BUILDER_IMAGE:-local/jp71-builder:jp71}
CUDA_VERSION=${CUDA_VERSION:-13.0}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
CUDA_ARCH=${CUDA_ARCH:-110}
ORT_TAG=${ORT_TAG:-v1.23.2}
ORT_COMMIT=${ORT_COMMIT:-a83fc4d58cb48eb68890dd689f94f28288cf2278}
SHERPA_TAG=${SHERPA_TAG:-v1.13.6}
SHERPA_COMMIT=${SHERPA_COMMIT:-1cb484af5e69d3c7803c1eb0b3b5ab8041e0e911}

HERE=$(dirname "$(realpath "$0")")
REPO=$(realpath "$HERE/../..")
mkdir -p "$WORK"

in_builder() {
    docker run --rm -v "$WORK:/w" -w /w \
        -e MAX_JOBS="${MAX_JOBS:-8}" \
        -e CUDA_VERSION="${CUDA_VERSION}" \
        -e CUDA_HOME="${CUDA_HOME}" \
        -e CPLUS_INCLUDE_PATH="${CUDA_HOME}/include/cccl" \
        -e CUDA_ARCH="${CUDA_ARCH}" \
        "$@" "$IMAGE" \
        bash -ec 'git config --global --add safe.directory "*"; '"$CMD"
}

case "$RECIPE" in
ort)
    [ -d "$WORK/onnxruntime" ] || git clone -q --depth 1 --branch "${ORT_TAG}" \
        --recurse-submodules --shallow-submodules https://github.com/microsoft/onnxruntime.git "$WORK/onnxruntime"
    if [ "${ORT_TAG}" = "v1.23.2" ]; then
        actual="$(git -C "$WORK/onnxruntime" rev-parse HEAD)"
        [ "${actual}" = "${ORT_COMMIT}" ] || {
            echo "[error] onnxruntime ${ORT_TAG} resolved to ${actual}, expected ${ORT_COMMIT}" >&2
            exit 1
        }
    fi
    # Apply local compatibility fixes idempotently (e.g. PadFusion null-shape
    # dereference on FP16 models such as SenseVoice GPU).
    for p in "$HERE"/patches/ort-*.patch; do
        [ -f "$p" ] || continue
        if ! patch -d "$WORK/onnxruntime" -p1 -R --dry-run -s < "$p" >/dev/null 2>&1; then
            patch -d "$WORK/onnxruntime" -p1 -s < "$p"
        fi
    done
    CMD='cd onnxruntime && ./build.sh --config Release --build_dir /w/ort-build \
        --build_shared_lib --build_wheel --parallel "$MAX_JOBS" --nvcc_threads 1 --skip_tests \
        --skip_submodule_sync --allow_running_as_root --compile_no_warning_as_error \
        --use_cuda --cuda_version "$CUDA_VERSION" --cuda_home "$CUDA_HOME" --cudnn_home /usr \
        --cmake_extra_defines CMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" onnxruntime_BUILD_UNIT_TESTS=OFF
        ls -lh /w/ort-build/Release/dist/*.whl
        sha256sum /w/ort-build/Release/dist/*.whl'
    in_builder ;;
sherpa)
    [ -d "$WORK/ort-build/Release" ] || { echo "build ort first (need $WORK/ort-build/Release)" >&2; exit 1; }
    [ -d "$WORK/sherpa-onnx" ] || git clone -q --depth 1 --branch "${SHERPA_TAG}" \
        https://github.com/k2-fsa/sherpa-onnx.git "$WORK/sherpa-onnx"
    if [ "${SHERPA_TAG}" = "v1.13.6" ]; then
        actual="$(git -C "$WORK/sherpa-onnx" rev-parse HEAD)"
        [ "${actual}" = "${SHERPA_COMMIT}" ] || {
            echo "[error] sherpa-onnx ${SHERPA_TAG} resolved to ${actual}, expected ${SHERPA_COMMIT}" >&2
            exit 1
        }
    fi
    # Stage only the shared libraries from ort-build/Release so sherpa-onnx's
    # CMake glob (libonnxruntime*) does not sweep ~80 MB of static .a build
    # archives into the wheel.
    CMD='rm -rf /w/ort-libs && mkdir -p /w/ort-libs
        cp -a /w/ort-build/Release/libonnxruntime*.so* /w/ort-libs/
        cd sherpa-onnx
        git checkout -- sherpa-onnx/python/sherpa_onnx/__init__.py 2>/dev/null || true
        rm -rf build dist sherpa_onnx.egg-info
        python3 setup.py bdist_wheel
        ls -lh dist/*.whl && sha256sum dist/*.whl'
    in_builder -e SHERPA_ONNXRUNTIME_LIB_DIR=/w/ort-libs \
        -e SHERPA_ONNXRUNTIME_INCLUDE_DIR=/w/onnxruntime/include/onnxruntime/core/session \
        -e SHERPA_ONNX_MAKE_ARGS=-j"${MAX_JOBS:-8}" \
        -e "SHERPA_ONNX_CMAKE_ARGS=-DSHERPA_ONNX_ENABLE_GPU=ON -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF -DSHERPA_ONNX_ENABLE_BINARY=OFF" ;;
whisper)
    # Build ggml 0.9.5 (CUDA 13 / sm_110) + libwhisper + whisper_turbo_worker
    # from the release's own sources plus perception/tools/whisper_turbo/*.patch.
    RELEASE=https://www.modelscope.cn/models/Flame4pd/asr-whisper-large-v3-turbo-q5-v1/resolve/de38ee8d9f5ae6399194a19a92028448ed26ab78
    mkdir -p "$WORK/release/source"
    for f in whisper.cpp whisper.h whisper_turbo_worker.cc; do
        [ -f "$WORK/release/source/$f" ] || curl -fsSL -o "$WORK/release/source/$f" "$RELEASE/source/$f"
    done
    [ -d "$WORK/whisper.cpp" ] || git clone -q --depth 1 --branch v1.8.3 \
        https://github.com/ggml-org/whisper.cpp.git "$WORK/whisper.cpp"
    rm -rf "$WORK/stage" && mkdir -p "$WORK/stage/src" "$WORK/stage/include"
    cp "$WORK/release/source/whisper.cpp" "$WORK/stage/src/"
    cp "$WORK/release/source/whisper.h" "$WORK/stage/include/"
    cp "$WORK/release/source/whisper_turbo_worker.cc" "$WORK/stage/"
    cp "$WORK/whisper.cpp/src/whisper-arch.h" "$WORK/stage/src/"
    cp -r "$WORK/whisper.cpp/ggml/include" "$WORK/stage/ggml-include"
    cp "$WORK/whisper.cpp/examples/json.hpp" "$WORK/stage/"
    ( cd "$WORK/stage" && patch -s -p2 -d src < "$REPO/perception/tools/whisper_turbo/whisper.cpp.patch" \
                       && patch -s -p2 < "$REPO/perception/tools/whisper_turbo/whisper_turbo_worker.cc.patch" )
    CMD='cmake -S whisper.cpp -B ggml-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
            -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DGGML_NATIVE=OFF \
            -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF
        cmake --build ggml-build --target ggml ggml-base ggml-cpu ggml-cuda -j "$MAX_JOBS"
        rm -rf jp71 && mkdir -p jp71/lib jp71/bin rt
        cp ggml-build/ggml/src/libggml.so.0.9.5 ggml-build/ggml/src/libggml-base.so.0.9.5 \
           ggml-build/ggml/src/libggml-cpu.so.0.9.5 ggml-build/ggml/src/ggml-cuda/libggml-cuda.so.0.9.5 jp71/lib/
        for l in jp71/lib/*.so.0.9.5; do ln -sf "$PWD/$l" rt/$(basename "$l" .0.9.5); done
        cd stage
        g++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -DWHISPER_SHARED -DWHISPER_BUILD \
            -DGGML_USE_CUDA -DGGML_USE_CPU -DWHISPER_VERSION="\"1.8.3\"" \
            -Iinclude -Isrc -Iggml-include src/whisper.cpp -L/w/rt -Wl,-rpath-link,/w/rt \
            -Wl,--allow-shlib-undefined -lggml -lggml-base -lpthread \
            -Wl,-soname,libwhisper.so.1 -o /w/jp71/lib/libwhisper.so.1.8.3
        ln -sf /w/jp71/lib/libwhisper.so.1.8.3 /w/rt/libwhisper.so
        g++ -O2 -std=c++17 -Iinclude -Iggml-include -I. whisper_turbo_worker.cc \
            -L/w/rt -Wl,-rpath-link,/w/rt -Wl,--allow-shlib-undefined \
            -Wl,--enable-new-dtags,-rpath,"\$ORIGIN/../lib" -lwhisper -o /w/jp71/bin/whisper_turbo_worker
        cd /w && rm -rf rt && find jp71 -type f -printf "%s " -exec sha256sum {} \;'
    in_builder ;;
*)
    echo "unknown recipe: $RECIPE (ort | sherpa | whisper)" >&2; exit 2 ;;
esac
