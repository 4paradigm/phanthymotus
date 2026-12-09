FROM ros:jazzy-ros-base-noble

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-numpy python3-opencv python3-yaml \
    ros-jazzy-rmw-fastrtps-cpp ros-jazzy-sensor-msgs ros-jazzy-std-msgs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY actucore/main.py /work/main.py
COPY actucore/plugins/__init__.py /work/plugins/__init__.py
COPY actucore/plugins/control_stream/ /work/plugins/control_stream/
COPY actucore/plugins/navi/ /work/plugins/navi/
COPY perception/utils/logsafe.py /work/logsafe.py
COPY actucore/deploy/a3-thor/config.yaml /work/config.yaml
COPY actucore/deploy/a3-thor/service.yml /deploy/service.yml

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ROS_DOMAIN_ID=42 \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp

# Fail the image build if the packaged runtime cannot load the card and its schema.
RUN /ros_entrypoint.sh python3 -c "from main import ActuCoreBundle, _load_config; bundle = ActuCoreBundle(_load_config(), None); assert [tool['name'] for tool in bundle.get_all_tools()] == ['navi']; assert bundle.dispatch('navi', {'action': 'info'})['state'] == 'idle'"

EXPOSE 15730
CMD ["python3", "/work/main.py"]
