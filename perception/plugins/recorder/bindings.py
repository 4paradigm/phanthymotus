"""Freeze each recorder channel by its actual upstream topic before subscribing."""
from copy import deepcopy
import re


ROS_TYPES = {
    'image/jpeg': 'sensor_msgs/msg/CompressedImage',
    'sensor/skeleton': 'std_msgs/msg/String',
}
_SAFE_KEY = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')


def _identity(value):
    return (isinstance(value, str) and 0 < len(value) <= 256
            and value == value.strip() and value.isprintable())


def resolve_streams(args, camera_map, expected_frame_ids):
    """Use the same camera_id/role/cam_key contract as the VLA camera map."""
    wires = args.get('input_bindings')
    if wires is None and not args.get('input_topics') and not args.get('input_topic'):
        wires = []
    if not isinstance(wires, list):
        raise ValueError('connected inputs require typed input_bindings from Core')
    if not isinstance(camera_map, dict) or not isinstance(expected_frame_ids, dict):
        raise ValueError('camera_map and expected_frame_ids must be objects keyed by topic')
    camera_info = args.get('camera_info', {})
    if not isinstance(camera_info, dict):
        raise ValueError('camera_info must be keyed by topic')
    streams = {}
    identities, roles, keys = set(), set(), set()
    for wire in wires:
        if not isinstance(wire, dict):
            raise ValueError('each input binding must be an object')
        topic, fmt = wire.get('topic'), wire.get('format')
        if not _identity(topic) or not topic.startswith('/') or topic in streams:
            raise ValueError(f'invalid or duplicate input topic: {topic!r}')
        if not isinstance(fmt, str) or fmt not in ROS_TYPES:
            raise ValueError(f'{topic}: unsupported recorder format {fmt!r}')
        stream = {'topic': topic, 'format': fmt, 'ros_type': ROS_TYPES[fmt]}
        streams[topic] = stream
        if fmt != 'image/jpeg':
            continue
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
            stream['id_source'] = 'raw_topic'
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
    named_topics = args.get('input_topics')
    if named_topics is not None:
        if (not isinstance(named_topics, list)
                or not all(isinstance(t, str) for t in named_topics)
                or set(named_topics) != streams.keys()):
            raise ValueError('input_bindings and input_topics disagree')
    if args.get('input_topic') and args['input_topic'] not in streams:
        raise ValueError('input_topic is missing from input_bindings')
    return {topic: streams[topic] for topic in sorted(streams)}
