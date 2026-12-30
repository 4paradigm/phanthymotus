#!/usr/bin/env bash
# Rebuild the Qwen3-ASR native CUDA worker (`qwen3_asr_worker.native`) shipped in
# wangxinghong/asr-qwen3-0.6b-q5-v1 from upstream handy-computer/transcribe.cpp at
# fcdf11ce393741db1bf7a84c9d3b6d74c6684866 plus the verbatim patch and worker beside
# this script (kept verbatim to preserve exact provenance for release c2d880ab).
# The published release pairs this ELF (`jp*/bin/qwen3_asr_worker.native`) with a
# thin launcher (`jp*/bin/qwen3_asr_worker`) executed by `install_qwen3_asr.py`.
#
# Host preconditions (cannot be satisfied from the perception image alone):
#   - Jetson Orin host running JetPack 5.1.1 with /usr/local/cuda-11.4 installed
#   - Separately fetched cmake >= 3.18 binary (Ubuntu 20.04 ships cmake 3.16)
#
# Runs inside the perception JP5.1.1 Ubuntu 20.04 image and enforces a GLIBC <= 2.29
# ceiling (the published c2d880ab binary's actual max symbols via `readelf -V` are
# GLIBC_2.29 / GLIBCXX_3.4.26, compatible with both JP5.1.1 and JP6.1).
#
#   build.sh <perception-jp511-image> <transcribe.cpp-tree> <cmake>=3.18-bin> <out-dir>
#
# Example:
#   ./build.sh phanthymotus-perception:jp5.11 ./transcribe.cpp /opt/cmake/bin/cmake ./out
set -euo pipefail

if [ "$#" -ne 4 ]; then
  echo "usage: $0 <jp511-image> <transcribe.cpp-tree> <cmake-bin> <out-dir>" >&2
  exit 2
fi

IMAGE=$1
UPSTREAM=$(realpath "$2")
CMAKE_BIN=$(realpath "$3")
OUT=$(realpath -m "$4")
HERE=$(dirname "$(realpath "$0")")
CMAKE_DIR=$(dirname "$(dirname "$CMAKE_BIN")")
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$OUT"
cp -a "$UPSTREAM" "$WORK/transcribe.cpp"
mkdir -p "$WORK/transcribe.cpp/examples/fast_worker"
cp "$HERE/asr_fast_worker.cpp" "$WORK/transcribe.cpp/examples/fast_worker/asr_fast_worker.cpp"
cp "$HERE/CMakeLists.txt" "$WORK/transcribe.cpp/examples/fast_worker/CMakeLists.txt"
( cd "$WORK/transcribe.cpp" && patch -s -p1 < "$HERE/transcribe.cpp.patch" )

docker run --rm --network none --entrypoint /bin/bash \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  -v "$WORK/transcribe.cpp:/src:ro" \
  -v "$CMAKE_DIR:/cmake:ro" \
  -v /usr/local/cuda-11.4:/usr/local/cuda-11.4:ro \
  -v "$OUT:/out" \
  "$IMAGE" -lc '
set -euo pipefail
export PATH="/usr/local/cuda-11.4/bin:$PATH"
export CUDACXX="/usr/local/cuda-11.4/bin/nvcc"
export CUDA_HOME="/usr/local/cuda-11.4"
/cmake/bin/cmake -S /src -B /tmp/build-qwen3 \
  -DCMAKE_BUILD_TYPE=Release \
  -DTRANSCRIBE_CUDA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DCUDAToolkit_ROOT=/usr/local/cuda-11.4 \
  -DTRANSCRIBE_BUILD_TESTS=OFF \
  -DTRANSCRIBE_BUILD_TOOLS=OFF \
  -DTRANSCRIBE_BUILD_EXAMPLES=ON \
  "-DCMAKE_EXE_LINKER_FLAGS=-L/usr/local/cuda-11.4/lib64/stubs -lcuda -Wl,--allow-shlib-undefined"
/cmake/bin/cmake --build /tmp/build-qwen3 --target asr_fast_worker -j"$(nproc)"
BIN=/tmp/build-qwen3/bin/asr_fast_worker
if readelf -V "$BIN" | awk "/Version needs/,/^$/" | grep -qE "GLIBC_2\.3[0-9]|GLIBCXX_3\.4\.(2[7-9]|3[0-9])"; then
  echo "ERROR: Binary requires GLIBC > 2.29 or GLIBCXX > 3.4.26" >&2
  exit 1
fi
strip -s "$BIN"
cp "$BIN" /out/qwen3_asr_worker.native
chmod 755 /out/qwen3_asr_worker.native
chown "$HOST_UID:$HOST_GID" /out/qwen3_asr_worker.native
echo "$(stat -c %s /out/qwen3_asr_worker.native) $(sha256sum /out/qwen3_asr_worker.native | cut -d" " -f1) /out/qwen3_asr_worker.native"
'
