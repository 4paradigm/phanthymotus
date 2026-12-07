ARG A3_THOR_BASE_IMAGE=local/a3-thor-ubuntu:noble-24.04.4
FROM ${A3_THOR_BASE_IMAGE}
ARG REVISION
LABEL org.opencontainers.image.revision=${REVISION} \
      org.opencontainers.image.title="Phanthymotus Perception for A3 Thor"
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates python3 python3-numpy python3-opencv python3-requests python3-websockets \
        python3-yaml libspdlog1.12 libtinyxml2-10 liblttng-ust1t64 libpython3.12t64 \
    && rm -rf /var/lib/apt/lists/*
COPY perception/ /app/
COPY runtime-python/ /opt/thor/python/
COPY ros-audio/ /opt/ros-audio/
COPY models/ /models/
COPY config.yaml /etc/perception/thor.yaml
COPY service.yml /deploy/service.yml
COPY entrypoint.sh /usr/local/bin/perception-a3-thor
WORKDIR /app
ENV CONFIG_PATH=/etc/perception/thor.yaml \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ROS_DOMAIN_ID=42 \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    FASTRTPS_DEFAULT_PROFILES_FILE=/opt/phanthy-motus/dds-local.xml
ENTRYPOINT ["/bin/bash", "/usr/local/bin/perception-a3-thor"]
CMD ["/usr/bin/python3", "/app/main.py"]
