#!/usr/bin/env bash
# build.sh — recipes for the DRIVE OS line's native artefacts, run in the
# driveos-builder image (see Dockerfile beside this file).
#
#   build.sh ort     <work dir>   onnxruntime-gpu 1.23.2 wheel (CUDA 12.8, cuDNN 9.7.1, sm_101)
#   build.sh sherpa  <work dir>   sherpa-onnx 1.13.6+cuda wheel, against that same onnxruntime
#   build.sh whisper <work dir>   ggml 0.9.5 + libwhisper + whisper_turbo_worker (dos70 runtime)
#
# <work dir> is a host directory mounted at /w; sources are fetched into it and
# outputs land under it. Each recipe prints the sha256 of what it produced: pin
# *those* after uploading to COS and re-downloading. A rebuild of the same
# source is not byte-identical everywhere (whisper: the worker, libwhisper,
# libggml and libggml-cpu were; libggml-base and libggml-cuda were not), so a
# rebuild always means re-pinning.
#
# What each output is pinned in:
#   ort, sherpa  perception/deploy/driveos/requirements.cuda.lock
#   whisper      perception/utils/install_whisper_turbo.py  DOS70_RUNTIME
set -euo pipefail
RECIPE=${1:?recipe: ort | sherpa | whisper}
WORK=$(realpath -m "${2:?work dir}")
IMAGE=${DRIVEOS_BUILDER_IMAGE:-local/driveos-builder:dos70}
HERE=$(dirname "$(realpath "$0")")
REPO=$(realpath "$HERE/../..")
mkdir -p "$WORK"
in_builder() {
    docker run --rm -v "$WORK:/w" -w /w -e MAX_JOBS="${MAX_JOBS:-8}" "$@" "$IMAGE" \
        bash -ec 'git config --global --add safe.directory "*"; '"$CMD"
}

case "$RECIPE" in
ort)
    [ -d "$WORK/onnxruntime" ] || git clone -q --depth 1 --branch v1.23.2 \
        --recurse-submodules --shallow-submodules https://github.com/microsoft/onnxruntime.git "$WORK/onnxruntime"
    CMD='cd onnxruntime && ./build.sh --config Release --build_dir /w/ort-build \
        --build_shared_lib --build_wheel --parallel "$MAX_JOBS" --nvcc_threads 1 --skip_tests \
        --skip_submodule_sync --allow_running_as_root --compile_no_warning_as_error \
        --use_cuda --cuda_version 12.8 --cuda_home /usr/local/cuda-12.8 --cudnn_home /usr \
        --cmake_extra_defines CMAKE_CUDA_ARCHITECTURES=101 onnxruntime_BUILD_UNIT_TESTS=OFF
        sha256sum /w/ort-build/Release/dist/*.whl'
    in_builder ;;
sherpa)
    [ -d "$WORK/ort-build/Release" ] || { echo "build ort first" >&2; exit 1; }
    [ -d "$WORK/sherpa-onnx" ] || git clone -q --depth 1 --branch v1.13.6 \
        https://github.com/k2-fsa/sherpa-onnx.git "$WORK/sherpa-onnx"
    CMD='cd sherpa-onnx && python3 setup.py bdist_wheel && sha256sum dist/*.whl'
    in_builder -e SHERPA_ONNXRUNTIME_LIB_DIR=/w/ort-build/Release \
        -e SHERPA_ONNXRUNTIME_INCLUDE_DIR=/w/onnxruntime/include/onnxruntime/core/session \
        -e SHERPA_ONNX_MAKE_ARGS=-j"${MAX_JOBS:-8}" \
        -e "SHERPA_ONNX_CMAKE_ARGS=-DSHERPA_ONNX_ENABLE_GPU=ON -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF -DSHERPA_ONNX_ENABLE_BINARY=OFF" ;;
whisper)
    # The release's own sources (whisper.cpp/.h and the worker) plus our patches,
    # exactly as perception/tools/whisper_turbo/build.sh does for the Jetson
    # lines — except that ggml is ours too, since the release only ships Orin
    # (sm_87) ggml. whisper.cpp v1.8.3 is 2eeeba5, the release's runtime commit.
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
            -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=101 -DGGML_NATIVE=OFF \
            -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF
        cmake --build ggml-build --target ggml ggml-base ggml-cpu ggml-cuda -j "$MAX_JOBS"
        rm -rf dos70 && mkdir -p dos70/lib dos70/bin rt
        cp ggml-build/ggml/src/libggml.so.0.9.5 ggml-build/ggml/src/libggml-base.so.0.9.5 \
           ggml-build/ggml/src/libggml-cpu.so.0.9.5 ggml-build/ggml/src/ggml-cuda/libggml-cuda.so.0.9.5 dos70/lib/
        for l in dos70/lib/*.so.0.9.5; do ln -sf "$PWD/$l" rt/$(basename "$l" .0.9.5); done
        cd stage
        g++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -DWHISPER_SHARED -DWHISPER_BUILD \
            -DGGML_USE_CUDA -DGGML_USE_CPU -DWHISPER_VERSION="\"1.8.3\"" \
            -Iinclude -Isrc -Iggml-include src/whisper.cpp -L/w/rt -Wl,-rpath-link,/w/rt \
            -Wl,--allow-shlib-undefined -lggml -lggml-base -lpthread \
            -Wl,-soname,libwhisper.so.1 -o /w/dos70/lib/libwhisper.so.1.8.3
        ln -sf /w/dos70/lib/libwhisper.so.1.8.3 /w/rt/libwhisper.so
        g++ -O2 -std=c++17 -Iinclude -Iggml-include -I. whisper_turbo_worker.cc \
            -L/w/rt -Wl,-rpath-link,/w/rt -Wl,--allow-shlib-undefined \
            -Wl,--enable-new-dtags,-rpath,"\$ORIGIN/../lib" -lwhisper -o /w/dos70/bin/whisper_turbo_worker
        cd /w && rm -rf rt && find dos70 -type f -printf "%s " -exec sha256sum {} \;'
    in_builder ;;
*)
    echo "unknown recipe: $RECIPE (ort | sherpa | whisper)" >&2; exit 2 ;;
esac
