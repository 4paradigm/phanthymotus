#!/usr/bin/env bash
# Build the native DriveOS Perception image from a source revision and pinned model bundle.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
recipe="$repo_root/perception/deploy/thor-vop"
models_dir=""
vits2_model_dir=""
work_dir=""
image=""
push=false
register=false

usage() {
    cat <<'USAGE'
Usage: build_perception.sh --target a3-thor --models-dir PATH [--work-dir PATH]
                           [--vits2-model-dir PATH] [--image REF] [--push] [--register]
Run on Linux ARM64 with ROS Jazzy, colcon, Docker and the A3 Thor model bundle.
--register also needs RESOURCE_CENTER_API_KEY and an A3 Thor architecture in Resource Center.
USAGE
}

while (( $# )); do
    case "$1" in
        --models-dir|--vits2-model-dir|--work-dir|--image)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { usage >&2; exit 2; }
            case "$1" in
                --models-dir) models_dir="$2" ;;
                --vits2-model-dir) vits2_model_dir="$2" ;;
                --work-dir) work_dir="$2" ;;
                --image) image="$2" ;;
            esac
            shift 2 ;;
        --push) push=true; shift ;;
        --register) register=true; shift ;;
        --help|-h) usage; exit ;;
        *) printf 'Unknown A3 Thor option %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -d "$models_dir" ]] || { usage >&2; exit 2; }
[[ "$(uname -s)/$(uname -m)" == Linux/aarch64 ]] || {
    printf 'The A3 Thor build requires a native Linux ARM64 runner.\n' >&2
    exit 2
}
if $register && { ! $push || [[ -z "${RESOURCE_CENTER_API_KEY:-}" ]]; }; then
    printf '%s\n' '--register requires --push and RESOURCE_CENTER_API_KEY.' >&2
    exit 2
fi

revision="${A3_THOR_SOURCE_REVISION:-}"
if [[ -z "$revision" ]]; then
    revision="$(git -C "$repo_root" rev-parse HEAD)"
fi
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || { printf 'Expected a full source commit SHA.\n' >&2; exit 2; }
if [[ -z "$image" ]]; then
    image="local/perception:release.$(date +%y%m%d).${revision:0:7}-a3-thor-cu128-trt1013"
fi
if $push && { [[ "${image%%/*}" != *.* ]] || [[ "$image" != *:* ]]; }; then
    printf '%s\n' '--push requires an explicit registry image and tag.' >&2
    exit 2
fi

models_dir="$(cd "$models_dir" && pwd)"
work_dir="${work_dir:-$(dirname "$models_dir")/a3-perception-build}"
mkdir -p "$work_dir/cache"
work_dir="$(cd "$work_dir" && pwd)"
cache="$work_dir/cache"
context="$(mktemp -d "$work_dir/context.XXXXXX")"
trap 'rm -rf -- "$context"' EXIT

fetch() {
    local url="$1" sha="$2" path="$3"
    if ! printf '%s  %s\n' "$sha" "$path" | sha256sum --status -c -; then
        curl --fail --location --silent --show-error --retry 3 \
            --retry-all-errors --connect-timeout 10 "$url" -o "$path.part"
        printf '%s  %s\n' "$sha" "$path.part" | sha256sum -c -
        mv -f -- "$path.part" "$path"
    fi
}

base_image="${A3_THOR_BASE_IMAGE:-local/a3-thor-ubuntu:noble-24.04.4}"
if [[ "$base_image" == local/a3-thor-ubuntu:noble-24.04.4 ]] && ! docker image inspect "$base_image" >/dev/null 2>&1; then
    ubuntu=ubuntu-base-24.04.4-base-arm64.tar.gz
    fetch "https://cdimage.ubuntu.com/ubuntu-base/releases/noble/release/$ubuntu" \
        04207713ece899c3740823d33690441ad3a7f0ded1101aca744e2b0f37ac7ff2 "$cache/$ubuntu"
    docker import "$cache/$ubuntu" "$base_image"
fi

mkdir -p "$context/models" "$context/runtime-python"
while read -r _ asset; do
    install -D -m 0644 "$models_dir/$asset" "$context/models/$asset"
done < "$recipe/models.sha256"
(cd "$context/models" && sha256sum -c "$recipe/models.sha256")

thor_manifest="$models_dir/thor.sha256"
thor_models=(
    thor/depth/yolo26n-depth.engine
    thor/pose/yolo26s-pose.engine
    thor/ocr/det.engine
    thor/ocr/rec.engine
    thor/ocr/cls.engine
    thor/ocr/keys.txt
)
if [[ ! -f "$thor_manifest" ]]; then
    printf 'Missing Thor engine manifest: %s\n' "$thor_manifest" >&2
    exit 2
fi
for asset in "${thor_models[@]}"; do
    install -D -m 0644 "$models_dir/$asset" "$context/models/$asset"
done
# Only the staged files may be read by sha256sum. Validate the paths and
# require one pinned hash for every engine and the OCR vocabulary.
awk '
    NR == FNR { required[$0] = 1; next }
    NF != 2 || length($1) != 64 || $1 ~ /[^[:xdigit:]]/ || !($2 in required) { exit 1 }
    { delete required[$2] }
    END { if (length(required)) exit 1 }
' <(printf '%s\n' "${thor_models[@]}") "$thor_manifest" || {
    printf 'Invalid Thor engine manifest: %s\n' "$thor_manifest" >&2
    exit 2
}
(cd "$context/models" && sha256sum --strict -c "$thor_manifest")

if [[ -n "$vits2_model_dir" ]]; then
    mkdir -p "$context/models/vits2"
    cp -R "$vits2_model_dir/." "$context/models/vits2/"
    python3 "$recipe/build_vits2_models.py" verify "$context/models/vits2"
    while read -r sha url; do
        file="$cache/${url##*/}"
        fetch "$url" "$sha" "$file"
        case "${file##*/}" in
            jieba-*.tar.gz)
                tar -xzf "$file" -C "$context/runtime-python" --strip-components=1 jieba-0.42.1/jieba
                tar -xOf "$file" jieba-0.42.1/PKG-INFO > "$context/runtime-python/jieba/PKG-INFO" ;;
            Distance-*.tar.gz)
                tar -xzf "$file" -C "$context/runtime-python" --strip-components=1 distance/distance
                tar -xOf "$file" distance/LICENSE > "$context/runtime-python/distance/LICENSE" ;;
            *.whl) python3 -m zipfile -e "$file" "$context/runtime-python" ;;
        esac
    done < "$recipe/vits2-wheels.lock"
fi

while read -r sha url; do
    file="$cache/${url##*/}"
    fetch "$url" "$sha" "$file"
    python3 -m zipfile -e "$file" "$context/runtime-python"
done < "$recipe/wheels.lock"
pyvips="$cache/pyvips-3.1.0.tar.gz"
fetch "https://files.pythonhosted.org/packages/98/ed/612a836f3d5617ca9674b0d0d99249fc07cc016a7420789ad85bf5ad6999/pyvips-3.1.0.tar.gz" \
    f03013391164ba358ca8f61299ce9c4f7d127a8957c31614dbb229ddb3afaebb "$pyvips"
tar -xzf "$pyvips" -C "$context/runtime-python" --strip-components=1 pyvips-3.1.0/pyvips
tar -xOf "$pyvips" pyvips-3.1.0/LICENSE.txt > "$context/runtime-python/pyvips/LICENSE.txt"
find "$context/runtime-python/rapidocr/models" -type f -name '*.onnx' -delete
cp "$recipe/tensorrt.py" "$context/runtime-python/tensorrt.py"

(
    cd "$context"
    set +u
    source /opt/ros/jazzy/setup.bash
    CMAKE_BUILD_PARALLEL_LEVEL=2 colcon --log-base ros-log build \
        --base-paths "$repo_root/deploy/ros-base/audio_msgs" --merge-install \
        --build-base ros-build --install-base ros-audio \
        --packages-select audio_msgs --cmake-args -DCMAKE_BUILD_TYPE=Release
    source ros-audio/local_setup.bash
    python3 -c 'from audio_msgs.msg import AudioChunk; AudioChunk.__class__.__import_type_support__()'
)
cp -R "$repo_root/perception" "$context/perception"
cp "$recipe"/{Dockerfile,config.yaml,merge_config.py,service.yml,entrypoint.sh} "$context/"
cat > "$context/.dockerignore" <<'IGNORE'
ros-build/
ros-log/
**/__pycache__/
**/.pytest_cache/
IGNORE
docker build --network host --platform linux/arm64 --progress plain \
    --build-arg "A3_THOR_BASE_IMAGE=$base_image" \
    --build-arg "REVISION=$revision" -t "$image" "$context"
printf 'Image built: %s\n' "$image"

if $push; then
    # Use the builder's existing registry login or credential helper.
    docker push "$image"
fi

if $register; then
    registry_payload="$(python3 - "$image" <<'PY'
import json
import sys

image = sys.argv[1]
processors = (
    "asr", "tts", "vop", "visual_depth", "pose", "ocr", "aruco", "table_db",
    "soundevent", "echo_cancellation", "face_recognition", "audio_mixer", "measure",
)
actuators = ("barcode", "phanthy_music", "speaker_recognition")
print(json.dumps({
    "imageRef": image,
    "registryImage": "perception",
    "tag": image.rsplit(":", 1)[1],
    "category": "perception",
    "cpu_arch": "arm64",
    "acc_arch": "a3-thor",
    "name": "Perception Stack (A3 Thor)",
    "description": "Perception cards for A3 Thor with CPU audio and TensorRT vision",
    "cards": [
        {"name": name, "type": kind}
        for kind, names in (("processor", processors), ("actuator", actuators))
        for name in names
    ],
}))
PY
)"
    curl --fail-with-body --silent --show-error \
        -H "Content-Type: application/json" -H "x-api-key: $RESOURCE_CENTER_API_KEY" \
        --data-binary "$registry_payload" "${RESOURCE_CENTER_URL:-https://motus.phanthy.com}/api/admin/register"
fi
