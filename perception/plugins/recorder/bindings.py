"""Freeze each recorder channel by its actual upstream topic before subscribing."""
from copy import deepcopy
import re


_SAFE_KEY = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')


def _identity(value):
    return (isinstance(value, str) and 0 < len(value) <= 256
            and value == value.strip() and value.isprintable())


def resolve_streams(args, camera_map, expected_frame_ids):
    """Use the same camera_id/role/cam_key contract as the VLA camera map."""
    topics = args.get('input_topics', [])
    first = args.get('input_topic', '')
    if not isinstance(topics, list) or not isinstance(first, str):
        raise ValueError('expected input_topic as a name and input_topics as a list')
    topics = [*topics, *([first] if first else [])]
    if not isinstance(camera_map, dict) or not isinstance(expected_frame_ids, dict):
        raise ValueError('camera_map and expected_frame_ids must be objects keyed by topic')
    camera_info = args.get('camera_info', {})
    if not isinstance(camera_info, dict):
        raise ValueError('camera_info must be keyed by topic')
    # Earlier Recorder clients supplied per-edge hints. A hint never determines
    # the ROS message type: the publisher is authoritative.
    hints = {}
    wires = args.get('input_bindings', [])
    if not isinstance(wires, list):
        raise ValueError('input_bindings must be a list')
    for wire in wires:
        if not isinstance(wire, dict) or not _identity(wire.get('topic')):
            raise ValueError('each input binding requires a topic')
        topic = wire['topic']
        hint = {k: wire[k] for k in ('format', 'camera_info') if k in wire}
        if topic in hints and hints[topic] != hint:
            raise ValueError(f'{topic}: conflicting input bindings')
        hints[topic] = hint
    if any(not _identity(t) or not t.startswith('/') for t in [*topics, *hints]):
        raise ValueError('expected absolute ROS topic names')
    if topics and wires and set(topics) != hints.keys():
        raise ValueError('input_bindings and input_topics disagree')
    streams = {}
    identities, roles, keys = set(), set(), set()
    for topic in sorted(set(topics or hints)):
        wire = hints.get(topic, {})
        stream = {'topic': topic, 'ros_type': None, 'id_source': 'raw_topic'}
        if wire.get('format'):
            stream['format'] = wire['format']
        streams[topic] = stream
        declared = None
        if 'camera_info' in wire or topic in camera_info:
            info = wire.get('camera_info', camera_info.get(topic))
            if topic in camera_info and camera_info[topic] != info:
                raise ValueError(f'{topic}: conflicting camera_info declarations')
            if (not isinstance(info, dict) or info.get('schema') != 'motus.camera/1'
                    or info.get('topic') != topic or not _identity(info.get('id'))):
                raise ValueError(f'{topic}: camera_info must identify this exact motus.camera/1 port')
            stream['camera_info'] = deepcopy(info)
            declared = info['id']
        if topic in expected_frame_ids:
            expected = expected_frame_ids[topic]
            if not _identity(expected):
                raise ValueError(f'{topic}: expected_frame_ids requires a frame name')
            stream['expected_frame_id'] = expected
        if topic in camera_map:
            mapping = camera_map.get(topic)
            if not isinstance(mapping, dict) or mapping.keys() != {'camera_id', 'role', 'cam_key'}:
                raise ValueError(f'{topic}: camera_map requires camera_id, role and cam_key')
            camera_id, role, key = mapping['camera_id'], mapping['role'], mapping['cam_key']
            if declared is not None and camera_id != declared:
                raise ValueError(f'{topic}: camera_map conflicts with camera_info.id')
        elif declared is not None and _SAFE_KEY.fullmatch(declared):
            camera_id = role = key = declared
        else:
            # Archive by the exact ROS topic. No training feature is assigned until
            # a physical identity/role is established by the rig configuration.
            if declared is not None:
                if declared in identities:
                    raise ValueError(f'{topic}: duplicate camera_id')
                identities.add(declared)
                stream['camera_id'] = declared
            continue
        if (not _identity(camera_id) or not _identity(role)
                or not isinstance(key, str) or not _SAFE_KEY.fullmatch(key)):
            raise ValueError(f'{topic}: invalid camera_id, role or cam_key')
        if camera_id in identities or role in roles or key in keys:
            raise ValueError(f'{topic}: duplicate camera_id, role or cam_key')
        identities.add(camera_id)
        roles.add(role)
        keys.add(key)
        stream.update(camera_id=camera_id, role=role, cam_key=key,
                      id_source='camera_info' if declared else 'camera_map')
    return streams
