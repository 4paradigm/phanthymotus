"""Resolve recorded and inferred camera features from the same actual canvas inputs."""
import re


_KEY = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')  # one file/feature component


def _identity(value):
    return (isinstance(value, str) and 0 < len(value) <= 256 and value == value.strip()
            and value.isprintable())


def resolve_cameras(image_bindings, camera_map=None, *, legacy_single=False, expected_keys=None):
    """A nonempty map is exhaustive: it cannot add a wire or omit a required view.

    Keep the full driver identity. Only a safe final component can name a model
    feature; neither topic tails nor wire order establish camera identity.
    """
    if not isinstance(image_bindings, (list, tuple)):
        raise ValueError('image_bindings must be a list of actual image ports')
    if camera_map is not None and not isinstance(camera_map, dict):
        raise ValueError('camera_map must be an object keyed by topic')
    if expected_keys is not None and (
            not isinstance(expected_keys, list)
            or not all(isinstance(k, str) and _KEY.fullmatch(k) for k in expected_keys)
            or len(set(expected_keys)) != len(expected_keys)):
        raise ValueError('camera_keys must be a list of unique safe feature names')
    camera_map = camera_map or {}
    single = legacy_single and len(image_bindings) == 1
    cameras, seen_topics, seen_ids, seen_roles = {}, set(), set(), set()
    for wire in image_bindings:
        if not isinstance(wire, dict) or wire.get('format') not in ('image/jpeg', 'image/png', 'image/depth-zlib'):
            raise ValueError('expected a typed JPEG/PNG/depth-zlib camera binding')
        topic = wire.get('topic')
        if not _identity(topic) or not topic.startswith('/') or topic in seen_topics:
            raise ValueError(f'invalid or duplicate camera topic: {topic!r}')
        seen_topics.add(topic)
        declared = None
        if 'camera_info' in wire:
            info = wire['camera_info']
            if (not isinstance(info, dict) or info.get('schema') != 'motus.camera/1'
                    or info.get('topic') != topic or not _identity(info.get('id'))):
                raise ValueError(f'{topic}: camera_info must identify this exact motus.camera/1 port')
            declared = info['id']
        if camera_map:
            mapping = camera_map.get(topic)
            if not isinstance(mapping, dict) or mapping.keys() != {'camera_id', 'role', 'cam_key'}:
                raise ValueError(f'{topic}: camera_map requires camera_id, role and cam_key')
            camera_id, role, key = mapping['camera_id'], mapping['role'], mapping['cam_key']
            if declared is not None and camera_id != declared:
                raise ValueError(f'{topic}: configured camera_id conflicts with camera_info.id')
            source = 'camera_info' if declared is not None else 'camera_map'
        elif declared is not None:
            camera_id = role = key = declared
            source = 'camera_info'
            if not _KEY.fullmatch(declared):
                key = declared.rsplit('/', 1)[-1]
                if not _KEY.fullmatch(key) or (expected_keys is not None and key not in expected_keys):
                    if not single or expected_keys not in (None, ['cam0']):
                        raise ValueError(f'{topic}: camera ID has no matching safe model key; check camera_map')
                    key, source = 'cam0', 'legacy_single'
        elif single and expected_keys in (None, ['cam0']):
            camera_id = role = key = 'cam0'
            source = 'legacy_single'
        else:
            raise ValueError(f'{topic}: camera_info.id or explicit camera_map required')
        if not _identity(camera_id) or not _identity(role) or not isinstance(key, str) or not _KEY.fullmatch(key):
            raise ValueError(f'{topic}: camera_id/role must be nonempty and cam_key a safe feature name; check camera_map')
        if camera_id in seen_ids or role in seen_roles or key in cameras:
            raise ValueError(f'{topic}: duplicate camera_id, role or cam_key')
        seen_ids.add(camera_id)
        seen_roles.add(role)
        cameras[key] = dict(cam_key=key, camera_id=camera_id, role=role, topic=topic,
                            format=wire['format'], id_source=source)
    if camera_map.keys() - seen_topics:
        raise ValueError('camera_map has required camera topics not wired on the canvas')
    return dict(sorted(cameras.items()))
