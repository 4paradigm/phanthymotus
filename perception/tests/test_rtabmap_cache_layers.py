"""Offline cache-boundary and shell-scope checks, not a native Docker build."""
import io
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tarfile
import time

import pytest


DOCKERFILE = Path(__file__).parents[1] / 'Dockerfile.jetson'
ROS_BUILD_HELPER = DOCKERFILE.parent / 'tools/build_rtabmap_ros_group.sh'
BASE_PACKAGES = ('tf2 tf2_ros tf2_py tf2_ros_py tf2_eigen tf2_geometry_msgs '
                 'message_filters rtabmap_msgs rtabmap_conversions rtabmap_sync '
                 'rtabmap_util rtabmap_odom rtabmap_slam').split()
OPTIONAL_PACKAGES = ('pcl_conversions pcl_ros diagnostic_updater cv_bridge '
                     'image_geometry image_transport laser_geometry').split()


def layers():
    recipe = DOCKERFILE.read_text().replace('\\\n', ' ')
    instructions = re.findall(r'^(RUN|ARG|COPY) (.*)$', recipe, re.M)
    def index(marker):
        return next(i for i, (_, value) in enumerate(instructions) if marker in value)
    indexes = [index(marker) for marker in (
        'sparse-checkout set cmake_modules corelib utilite',
        'cmake --build /tmp/rtabmap-core-build',
        'fetch_rtabmap_source() {', 'bash /tmp/build_rtabmap_ros_group.sh foundations')]
    assert len(set(indexes)) == 4, 'source fetches and compiles need four distinct RUN layers'
    assert indexes == sorted(indexes)
    assert indexes[1] < index('RTABMAP_ROS_COMMIT=') < indexes[2]
    assert indexes[-1] < index('perception/main.py')
    return [instructions[i][1] for i in indexes]


def test_native_source_fetches_have_independent_cache_boundaries():
    core_fetch, core_build, ros_fetch, ros_build = layers()
    for fetch in (core_fetch, ros_fetch):
        assert 'cmake --build' not in fetch and 'colcon build' not in fetch
    for build in (core_build, ROS_BUILD_HELPER.read_text()):
        assert 'curl ' not in build and 'git ' not in build
        assert '. /opt/ros/humble/install/setup.bash' in build
    assert '--parallel 2' in core_build
    assert '--executor sequential' in ROS_BUILD_HELPER.read_text()


def test_native_compiles_reuse_persistent_cache_separated_by_jetpack():
    _, core_build, _, ros_build = layers()
    for build in (core_build, ros_build):
        assert build.startswith('--mount=type=cache,id=perception-rtabmap-ccache-jp${JP_VERSION},target=/var/cache/rtabmap-ccache ')
    for build in (core_build, ROS_BUILD_HELPER.read_text()):
        assert 'export CCACHE_DIR=/var/cache/rtabmap-ccache' in build
        assert '-DCMAKE_C_COMPILER_LAUNCHER=ccache' in build
        assert '-DCMAKE_CXX_COMPILER_LAUNCHER=ccache' in build
        assert 'CCACHE_COMPILERCHECK=content' in build


def test_every_colcon_build_streams_console_output():
    """CI review builds are killed after 600 s without output; colcon's default
    event handler batches progress per package, so a real compile looks hung.
    Each build must forward output directly — and do it before --cmake-args,
    whose values would otherwise swallow the flag."""
    recipe = DOCKERFILE.read_text().replace('\\\n', ' ')
    commands = [command for command in re.findall(r'^RUN (.*)$', recipe, re.M)
                if 'colcon build' in command]
    assert len(commands) == 1, 'audio_msgs is the only inline colcon build'
    commands += [ROS_BUILD_HELPER.read_text().replace('\\\n', ' ')]
    for command in commands:
        for invocation in re.findall(r'colcon build[^;]*', command):
            forwarded = invocation.find('--event-handlers console_direct+')
            cmake_args = invocation.find('--cmake-args')
            assert forwarded >= 0, invocation
            assert cmake_args < 0 or forwarded < cmake_args, invocation


def shell_fixture(tmp_path):
    """Use real shells/files/tar; replace only unavailable network/ROS/build tools."""
    ros = tmp_path / 'ros'
    (ros / 'lib').mkdir(parents=True)
    header = ros / 'include/geometry_msgs/geometry_msgs/msg/velocity_stamped.hpp'
    header.parent.mkdir(parents=True)
    header.write_text('// JP6.1 compatible underlay fixture\n')
    (tmp_path / 'lib').mkdir()
    (tmp_path / 'local/lib').mkdir(parents=True)
    (tmp_path / 'local/bin').mkdir(parents=True)
    (tmp_path / 'work').mkdir()
    for path in (ros / 'lib/librcutils.so',
                 ros / 'lib/libbuiltin_interfaces__rosidl_generator_c.so',
                 tmp_path / 'lib/libcrypto.so',
                 tmp_path / 'local/lib/librtabmap_core.so',
                 tmp_path / 'local/lib/libg2o_core.so',
                 tmp_path / 'local/bin/motus-saved-grid',
                 tmp_path / 'local/bin/rtabmap-reprocess'):
        path.touch()
    (tmp_path / 'local/bin/rtabmap-reprocess').chmod(0o755)
    (ros / 'setup.bash').write_text('''export TEST_ROS_READY=1
ros2() {
    case " ${MISSING_PACKAGES} " in *" $3 "*) return 1;; *) return 0;; esac
}
''')
    with tarfile.open(tmp_path / 'source.tar.gz', 'w:gz') as archive:
        content = b'project(source_fixture)\n'
        entry = tarfile.TarInfo('pinned-source/CMakeLists.txt')
        entry.size = len(content)
        archive.addfile(entry, io.BytesIO(content))
        message = tarfile.TarInfo('pinned-source/geometry_msgs/msg/VelocityStamped.msg')
        message_data = b'Twist velocity\n'
        message.size = len(message_data)
        archive.addfile(message, io.BytesIO(message_data))
    return r'''
curl() {
    printf '%s\n' "$*" >> "$TEST_ROOT/downloads"
    while [ "$1" != '-o' ]; do shift; done
    cp "$TEST_ROOT/source.tar.gz" "$2"
}
git() { return 91; }
ldd() {
    test -f "$1" || return 1
    printf '\tlibg2o_core.so => %s/local/lib/libg2o_core.so (0x0)\n' "$TEST_ROOT"
}
cmake() {
    test "$TEST_ROS_READY" = 1 || return 92
    printf '%s\n' "$*" >> "$TEST_ROOT/cmake-args"
    if [ "$1" = '-S' ]; then test -f "$2/CMakeLists.txt"; else return "$BUILD_STATUS"; fi
}
colcon() {
    test "$TEST_ROS_READY" = 1 || return 92
    printf '%s\n' "$@" > "$TEST_ROOT/colcon-args"
    printf '%s\n' "$LD_LIBRARY_PATH" > "$TEST_ROOT/build-library-path"
    return "$BUILD_STATUS"
}
'''


def run_layer(script, tmp_path, prelude, *, missing=(), build_status=0):
    # BuildKit consumes mount flags; the remainder runs in the build shell.
    script = re.sub(r'^--mount=\S+\s+', '', script)
    group = re.fullmatch(r'bash /tmp/build_rtabmap_ros_group\.sh (\w+)', script)
    if group:
        script = 'set -- ' + group[1] + '\n' + ROS_BUILD_HELPER.read_text()
    for old, new in (
        ('/opt/ros/humble/install', tmp_path / 'ros'),
        ('/usr/lib/aarch64-linux-gnu', tmp_path / 'lib'),
        ('/usr/local/lib', tmp_path / 'local/lib'),
        ('/usr/local/bin', tmp_path / 'local/bin'),
        ('/opt/rtabmap_ros', tmp_path / 'install'),
        ('/opt/rtabmap_stage', tmp_path / 'stage'),
        ('/var/cache/rtabmap-ccache', tmp_path / 'ccache'),
        ('/tmp/rtabmap-core-build', tmp_path / 'core-build'),
        ('/tmp/rtabmap-ws', tmp_path / 'workspace'),
        ('/tmp/build_rtabmap_ros_group.sh', tmp_path / 'group.sh'),
        ('/tmp/${source_name}.tar.gz', str(tmp_path) + '/${source_name}.tar.gz'),
        ('/work;', str(tmp_path / 'work') + ';'),
    ):
        script = script.replace(old, str(new))
    # Network fixtures use their own archive, but still exercise checksum verification.
    digest = hashlib.sha256((tmp_path / 'source.tar.gz').read_bytes()).hexdigest()
    script = re.sub(r'\b[0-9a-f]{64}\b', digest, script)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith('rtabmap_') and key != 'TEST_ROS_READY'}
    env.update(TEST_ROOT=str(tmp_path), MISSING_PACKAGES=' '.join(missing),
               BUILD_STATUS=str(build_status), RTABMAP_ROS_COMMIT='fixture-commit',
               LD_LIBRARY_PATH='/fixture/underlay')
    return subprocess.run(['bash', '-c', prelude + '\n' + script], env=env,
                          capture_output=True, text=True, timeout=10)


@pytest.mark.parametrize('missing', [(), ('cv_bridge', 'pcl_ros'), tuple(OPTIONAL_PACKAGES)])
def test_ros_package_selection_survives_a_fresh_build_shell(tmp_path, missing):
    _, _, fetch, _ = layers()
    prelude = shell_fixture(tmp_path)
    fetched = run_layer(fetch, tmp_path, prelude, missing=missing)
    assert fetched.returncode == 0, fetched.stdout + fetched.stderr
    assert not (tmp_path / 'colcon-args').exists()
    download_log = (tmp_path / 'downloads').read_bytes()
    assert b'common_interfaces' not in download_log
    for name in ('rtabmap_ros', 'message_filters', 'geometry2'):
        assert (tmp_path / 'workspace/src' / name / 'CMakeLists.txt').is_file()
    selected = []
    for group in ('foundations', 'support', 'util', 'odom', 'slam'):
        result = run_layer(ROS_BUILD_HELPER.read_text(), tmp_path, prelude + '\nset -- ' + group)
        assert result.returncode == 0, result.stdout + result.stderr
        args = (tmp_path / 'colcon-args').read_text().splitlines()
        selected.extend(args[args.index('--packages-select') + 1:args.index('--cmake-args')])
    expected = BASE_PACKAGES.copy()
    support_end = expected.index('rtabmap_util')
    expected[support_end:support_end] = [p for p in OPTIONAL_PACKAGES if p in missing]
    assert selected == expected
    assert (tmp_path / 'downloads').read_bytes() == download_log


def test_old_geometry_msgs_gets_only_the_missing_message_overlay(tmp_path):
    """JP5.11 must build VelocityStamped; compatible JP6.1 stays unchanged."""
    _, _, fetch, _ = layers()
    prelude = shell_fixture(tmp_path)
    (tmp_path / 'ros/include/geometry_msgs/geometry_msgs/msg/velocity_stamped.hpp').unlink()

    result = run_layer(fetch, tmp_path, prelude)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / 'workspace/src/geometry_msgs/msg/VelocityStamped.msg').is_file()
    assert not (tmp_path / 'workspace/src/common_interfaces').exists()
    downloads = (tmp_path / 'downloads').read_text()
    assert 'ros2/common_interfaces/tar.gz/53761cba9a000902602e7e695cb40de78eadee7f' in downloads

    built = run_layer(ROS_BUILD_HELPER.read_text(), tmp_path, prelude + '\nset -- foundations')
    assert built.returncode == 0, built.stdout + built.stderr
    args = (tmp_path / 'colcon-args').read_text().splitlines()
    selected = args[args.index('--packages-select') + 1:args.index('--cmake-args')]
    assert selected == ['geometry_msgs'] + BASE_PACKAGES[:BASE_PACKAGES.index('rtabmap_msgs')]


def test_ros_build_without_saved_package_selection_fails_before_colcon(tmp_path):
    prelude = shell_fixture(tmp_path)
    result = run_layer(ROS_BUILD_HELPER.read_text(), tmp_path, prelude + '\nset -- foundations')
    assert result.returncode != 0
    assert not (tmp_path / 'colcon-args').exists()


def test_ros_compile_failure_can_retry_without_downloading_sources(tmp_path):
    _, _, fetch, _ = layers()
    prelude = shell_fixture(tmp_path)
    fetched = run_layer(fetch, tmp_path, prelude, missing=('pcl_ros',))
    assert fetched.returncode == 0, fetched.stderr
    download_log = (tmp_path / 'downloads').read_bytes()
    build = ROS_BUILD_HELPER.read_text()
    prelude += '\nset -- support'
    failed = run_layer(build, tmp_path, prelude, build_status=37)
    assert failed.returncode == 37
    assert (tmp_path / 'workspace/src/rtabmap_ros/CMakeLists.txt').is_file()
    retried = run_layer(build, tmp_path, prelude)
    assert retried.returncode == 0, retried.stderr
    assert (tmp_path / 'downloads').read_bytes() == download_log


@pytest.mark.parametrize('build_status', [0, 37])
def test_core_build_runs_from_prepared_sources_in_a_fresh_shell(tmp_path, build_status):
    _, build, _, _ = layers()
    prelude = shell_fixture(tmp_path)
    source = tmp_path / 'workspace/src/rtabmap'
    source.mkdir(parents=True)
    (source / 'CMakeLists.txt').write_text('project(source_fixture)\n')
    result = run_layer(build, tmp_path, prelude, build_status=build_status)
    assert result.returncode == build_status, result.stdout + result.stderr
    assert not (tmp_path / 'downloads').exists()
    assert source.exists() == bool(build_status)


def test_ros_groups_only_depend_on_patches_for_their_packages():
    recipe = DOCKERFILE.read_text().replace(chr(92) + chr(10), ' ')
    instructions = re.findall(r'^(RUN|COPY) (.*)$', recipe, re.M)
    builds = {}
    for index, (op, run) in enumerate(instructions):
        marker = 'bash /tmp/build_rtabmap_ros_group.sh '
        if op != 'RUN' or marker not in run:
            continue
        group = run.split(marker)[1].split()[0].rstrip(';')
        assert group not in builds
        builds[group] = index
        assert run.startswith(
            '--mount=type=cache,id=perception-rtabmap-ccache-jp${JP_VERSION},'
            'target=/var/cache/rtabmap-ccache ')
    recovery_copy = next(i for i, (op, args) in enumerate(instructions)
                         if op == 'COPY' and 'VisualRecovery.h' in args)
    assert builds['support'] < recovery_copy, 'SLAM-only changes invalidate ROS support'
    assert tuple(builds) == ('foundations', 'support', 'util', 'odom', 'slam')
    for package, patch in (('util', 'bounded_preview_util_ros.patch'),
                           ('odom', 'rotation_hint_ros.patch'),
                           ('slam', 'bounded_preview_ros.patch'),
                           ('slam', 'visual_recovery_ros.patch')):
        group = tuple(builds).index(package)
        preceding_layer = tuple(builds.values())[group - 1]
        patch_copy = next(i for i, (op, args) in enumerate(instructions)
                          if op == 'COPY' and patch in args)
        assert preceding_layer < patch_copy < builds[package], patch
    assert builds['odom'] < recovery_copy < builds['slam']


def test_ros_group_helper_is_valid():
    data = ROS_BUILD_HELPER.read_text()
    assert subprocess.run(['bash', '-n', str(ROS_BUILD_HELPER)], check=False).returncode == 0
    assert 'time.sleep(60)' in data
    assert 'trap cleanup_heartbeat EXIT' in data
    assert 'MAKEFLAGS=-j2 colcon build --event-handlers console_direct+' in data
    assert '--packages-select "${selected[@]}" --cmake-args' in data
    assert '. /opt/rtabmap_ros/setup.bash' in data
    assert 'export CCACHE_COMPILERCHECK=content' in data


@pytest.mark.parametrize('group,expected', [
    ('foundations', ['geometry_msgs', 'tf2', 'tf2_ros', 'tf2_py',
                     'tf2_ros_py', 'tf2_eigen', 'tf2_geometry_msgs',
                     'message_filters']),
    ('support', ['rtabmap_msgs', 'rtabmap_conversions',
                 'rtabmap_sync', 'pcl_ros']),
    ('util', ['rtabmap_util']),
    ('odom', ['rtabmap_odom']),
    ('slam', ['rtabmap_slam']),
])
def test_ros_group_selection_and_colcon_failure_propagation(tmp_path, group, expected):
    prelude = shell_fixture(tmp_path) + '\nset -- ' + group
    helper = ROS_BUILD_HELPER.read_text()
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    packages = ['geometry_msgs'] + BASE_PACKAGES + ['pcl_ros']
    (workspace / 'packages.list').write_text(' '.join(packages) + '\n')
    result = run_layer(helper, tmp_path, prelude)
    assert result.returncode == 0, result.stdout + result.stderr
    args = (tmp_path / 'colcon-args').read_text().splitlines()
    actual = args[args.index('--packages-select') + 1:args.index('--cmake-args')]
    assert actual == expected
    assert '--event-handlers' in args and 'console_direct+' in args
    assert any(arg.startswith('-DPython3_EXECUTABLE=/') for arg in args)
    assert any(arg.startswith('-DPYTHON_EXECUTABLE=/') for arg in args)
    assert '-DCMAKE_C_COMPILER_LAUNCHER=ccache' in args
    assert '-DCMAKE_CXX_COMPILER_LAUNCHER=ccache' in args
    assert (tmp_path / 'build-library-path').read_text().strip() == (
        str(tmp_path / 'local/lib') + ':/fixture/underlay')
    failure = run_layer(helper, tmp_path, prelude, build_status=37)
    assert failure.returncode == 37, failure.stdout + failure.stderr


@pytest.mark.parametrize('build_status', [0, 37])
def test_ros_group_heartbeat_stops_and_preserves_build_status(tmp_path, build_status):
    _, _, fetch, _ = layers()
    prelude = shell_fixture(tmp_path)
    fetched = run_layer(fetch, tmp_path, prelude)
    assert fetched.returncode == 0, fetched.stdout + fetched.stderr
    # Run the real build helper with a shorter heartbeat interval.
    build = ROS_BUILD_HELPER.read_text().replace('time.sleep(60)', 'time.sleep(0.02)')
    build = build.replace('\nimport time\n',
        '\nimport os, time\nopen(os.environ["TEST_ROOT"]+"/heartbeat-pid", "w").write(str(os.getpid()))\n')
    prelude += '''
colcon() {
    python3 -c 'import time; time.sleep(0.15)'
    return "$BUILD_STATUS"
}
set -- slam
'''
    started = time.monotonic()
    result = run_layer(build, tmp_path, prelude, build_status=build_status)
    assert result.returncode == build_status, result.stdout + result.stderr
    assert 'ROS slam still compiling' in result.stdout
    assert time.monotonic() - started < 3, 'heartbeat kept build log pipes open after colcon exited'
    pid = int((tmp_path / 'heartbeat-pid').read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_rtabmap_runtime_overlay_strips_dev_artifacts_before_copy():
    recipe = DOCKERFILE.read_text().replace(chr(92) + chr(10), ' ')
    instructions = re.findall(r'^(FROM|RUN|COPY) (.*)$', recipe, re.M)
    copy_idx = next(
        i for i, (op, val) in enumerate(instructions)
        if op == 'COPY' and '--from=rtabmap-builder /opt/rtabmap_ros/' in val
    )
    strip_idx = next(
        i for i, (op, val) in enumerate(instructions)
        if op == 'RUN' and 'rm -rf /opt/rtabmap_ros/include' in val
    )
    strip_cmd = instructions[strip_idx][1]
    assert strip_idx < copy_idx
    assert '/opt/rtabmap_ros/lib/pkgconfig' in strip_cmd
    assert '-name cmake -exec rm -rf {} +' in strip_cmd
    assert "-name '*.a' -delete" in strip_cmd
    assert 'rm -rf /tmp/rtabmap-ws /tmp/build_rtabmap_ros_group.sh' in strip_cmd


def test_bind_mounted_rtabmap_smoke_sets_pythonpath_for_plugins():
    recipe = DOCKERFILE.read_text().replace(chr(92) + chr(10), ' ')
    instructions = re.findall(r'^(FROM|RUN|COPY) (.*)$', recipe, re.M)
    smoke_cmd = next(
        val for op, val in instructions
        if op == 'RUN' and '/tmp/rtabmap_pointcloud_smoke.py' in val
    )
    assert '--mount=type=bind,source=perception/tools/rtabmap_pointcloud_smoke.py,target=/tmp/rtabmap_pointcloud_smoke.py' in smoke_cmd
    assert 'PYTHONPATH="/work${PYTHONPATH:+:${PYTHONPATH}}"' in smoke_cmd
