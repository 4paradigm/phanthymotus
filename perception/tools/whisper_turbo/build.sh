#!/usr/bin/env bash
# Rebuild the Whisper Turbo libwhisper + worker that utils/install_whisper_turbo.py
# pins as OVERRIDES, from the release's own sources plus the patches beside this
# script. Run on the Jetson whose JetPack line you are building for.
#
#   build.sh <511|61> <perception image> <release dir> <whisper.cpp tree> <out dir>
#
#   release dir       an installed release (MODEL_DIR): source/ is fetched there
#                     by hand (see below), jp<JP>/lib holds the libggml* to link
#   whisper.cpp tree  upstream whisper.cpp at 2eeeba5 (the release's runtime
#                     commit), for whisper-arch.h, ggml/include and json.hpp
#
# The release ships source/whisper.cpp, source/whisper.h and
# source/whisper_turbo_worker.cc but the installer does not fetch them:
#   curl -fLO <BASE_URL>/source/<file>   for each, into <release dir>/source/
#
# Built inside the perception image, never on the host: the binaries must link
# against the image's glibc (JP5 is 2.31; release de38ee8 linked against 2.34
# and could not start there). GGML_USE_CUDA/GGML_USE_CPU are what ggml's CMake
# hands its dependents; without them the KV-cache padding differs and near-tie
# transcripts change.
set -euo pipefail
JP=$1 IMAGE=$2 RELEASE=$(realpath "$3") UPSTREAM=$(realpath "$4") OUT=$(realpath -m "$5")
case $JP in 511) WORKER=whisper_turbo_worker.native ;; 61) WORKER=whisper_turbo_worker ;;
            *) echo "JetPack must be 511 or 61" >&2; exit 2 ;; esac
HERE=$(dirname "$(realpath "$0")")
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/src" "$WORK/include" "$OUT"
cp "$RELEASE/source/whisper.cpp" "$WORK/src/whisper.cpp"
cp "$RELEASE/source/whisper.h" "$WORK/include/whisper.h"
cp "$RELEASE/source/whisper_turbo_worker.cc" "$WORK/whisper_turbo_worker.cc"
cp "$UPSTREAM/src/whisper-arch.h" "$WORK/src/"
cp -r "$UPSTREAM/ggml/include" "$WORK/ggml-include"
cp "$UPSTREAM/examples/json.hpp" "$WORK/"
( cd "$WORK" && patch -s -p2 -d src < "$HERE/whisper.cpp.patch" \
             && patch -s -p2 < "$HERE/whisper_turbo_worker.cc.patch" )
docker run --rm --network none --entrypoint bash -e WORKER="$WORKER" \
    -v "$WORK:/b" -v "$RELEASE/jp$JP/lib:/rt:ro" -v "$OUT:/out" "$IMAGE" -c '
set -eu; cd /b
g++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -DWHISPER_SHARED -DWHISPER_BUILD \
    -DGGML_USE_CUDA -DGGML_USE_CPU -DWHISPER_VERSION="\"1.8.3\"" \
    -Iinclude -Isrc -Iggml-include src/whisper.cpp -L/rt -Wl,-rpath-link,/rt \
    -Wl,--allow-shlib-undefined -lggml -lggml-base -lpthread \
    -Wl,-soname,libwhisper.so.1 -o /out/libwhisper.so.1.8.3
ln -sf libwhisper.so.1.8.3 /out/libwhisper.so.1
g++ -O2 -std=c++17 -Iinclude -Iggml-include -I. whisper_turbo_worker.cc \
    -L/out -L/rt -Wl,-rpath-link,/rt -Wl,-rpath-link,/out -Wl,--allow-shlib-undefined \
    -Wl,--enable-new-dtags,-rpath,"\$ORIGIN/../lib" -lwhisper -o /out/$WORKER
rm /out/libwhisper.so.1
for f in /out/libwhisper.so.1.8.3 /out/$WORKER; do
  echo "$(stat -c %s $f) $(sha256sum $f | cut -d" " -f1) $(objdump -T $f | grep -oE "GLIBC_[0-9.]+" | sort -Vu | tail -1) $f"
done'
