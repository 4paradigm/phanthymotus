ARG A3_THOR_BASE_IMAGE=local/a3-thor-ubuntu:noble-24.04.4
FROM ${A3_THOR_BASE_IMAGE} AS runtime
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates python3 python3-numpy python3-opencv python3-requests python3-websockets \
        ffmpeg libvips42t64 libespeak-ng1 python3-pil python3-yaml \
        python3-antlr4 python3-cffi python3-coloredlogs python3-colorlog \
        python3-flatbuffers python3-packaging python3-protobuf \
        python3-six python3-sympy python3-tqdm python3-typing-extensions \
        libspdlog1.12 libtinyxml2-10 liblttng-ust1t64 libpython3.12t64 \
    && rm -rf /var/lib/apt/lists/*
COPY runtime-python/ /opt/thor/python/
RUN PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/thor/python python3 -c '\
import cv2, kaldifst, onnxruntime, pypinyin, pyvips, zxingcpp; \
from ai_edge_litert.interpreter import Interpreter; \
from rapidocr.ch_ppocr_det.utils import DBPostProcess; \
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode; \
cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)'

FROM runtime
ARG REVISION
LABEL org.opencontainers.image.revision=${REVISION} \
      org.opencontainers.image.title="Phanthymotus Perception for A3 Thor"
COPY perception/ /app/
RUN cd /app && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/thor/python \
    python3 -m plugins.thai_frontend
RUN PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/thor/python python3 -c '\
from janome.tokenizer import Tokenizer; \
reading = "".join(token.reading if token.reading != "*" else token.surface for token in Tokenizer().tokenize("今日は日本です")); \
assert reading.startswith("キョウハ") and not any(0x4E00 <= ord(char) <= 0x9FFF for char in reading), reading'
COPY ros-audio/ /opt/ros-audio/
COPY models/ /models/
RUN if [ -f /models/vits2/engines/a3-thor/manifest.json ]; then \
      PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/thor/python python3 -c 'import inflect, jieba, nltk, wetext; from importlib.util import find_spec; assert find_spec("g2p_en")'; \
    fi
COPY config.yaml merge_config.py /opt/thor/config/
RUN mkdir -p /etc/perception && python3 /opt/thor/config/merge_config.py \
    /app/config.yaml /opt/thor/config/config.yaml /etc/perception/thor.yaml
COPY service.yml /deploy/service.yml
COPY entrypoint.sh /usr/local/bin/perception-a3-thor
WORKDIR /app
ENV CONFIG_PATH=/etc/perception/thor.yaml \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PERCEPTION_TRT_BUNDLE_DIR=/models/thor \
    PERCEPTION_VITS2_ENGINE_FAMILY=a3-thor \
    ROS_DOMAIN_ID=42 \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    FASTRTPS_DEFAULT_PROFILES_FILE=/opt/phanthy-motus/dds-local.xml
ENTRYPOINT ["/bin/bash", "/usr/local/bin/perception-a3-thor"]
CMD ["/usr/bin/python3", "/app/main.py"]
