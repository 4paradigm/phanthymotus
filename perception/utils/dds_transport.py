"""Process-private DDS receive buffers for fragmented camera messages."""
import atexit
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp
import xml.etree.ElementTree as ET


def receive_environment(directory):
    """Copy an explicit UDP profile without changing transport isolation.

    When rewritten, `native-dds.xml` is written as a process-private copy inside
    `directory` and the mounted source profile file is left untouched.
    """
    env = dict(os.environ)
    profile = env.get('FASTRTPS_DEFAULT_PROFILES_FILE')
    if not profile:
        return env
    if not Path(profile).is_file():
        raise RuntimeError(
            "DDS profile must be a readable regular file: " + str(profile) +
            "; repair the FASTRTPS_DEFAULT_PROFILES_FILE mount before starting Perception. "
            "Refusing to start ROS with an unisolated fallback profile.")
    try:
        tree = ET.parse(profile)
    except (ET.ParseError, OSError) as exc:
        raise RuntimeError(
            f'DDS profile is not valid XML: {profile} ({exc}); '
            'repair FASTRTPS_DEFAULT_PROFILES_FILE before starting Perception. '
            'Refusing to start ROS with an unisolated fallback profile.') from exc
    changed = False
    for transport in tree.findall('.//{*}transport_descriptor'):
        kind = transport.find('{*}type')
        if kind is None or kind.text != 'UDPv4':
            continue
        size = transport.find('{*}receiveBufferSize')
        if size is None:
            prefix = transport.tag.rpartition('}')[0] + '}' if '}' in transport.tag else ''
            size = ET.SubElement(transport, prefix+'receiveBufferSize')
        try:
            current = int((size.text or '').strip() or '0')
        except ValueError:
            current = 0
        size.text = str(max(1048576, current))
        changed = True
    if changed:
        path = Path(directory)/'native-dds.xml'
        root_tag = tree.getroot().tag
        if root_tag.startswith('{') and '}' in root_tag:
            ET.register_namespace('', root_tag[1:root_tag.index('}')])
        tree.write(path, encoding='unicode')
        env['FASTRTPS_DEFAULT_PROFILES_FILE'] = str(path)
    return env


@contextmanager
def receive_buffer_profile():
    """Keep the profile file alive for the process lifetime (including child workers)."""
    key = 'FASTRTPS_DEFAULT_PROFILES_FILE'
    original = os.environ.get(key)
    directory = mkdtemp(prefix='motus-dds-')
    atexit.register(shutil.rmtree, directory, True)
    env = receive_environment(directory)
    try:
        if key in env:
            os.environ[key] = env[key]
        yield
    finally:
        if original is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = original
