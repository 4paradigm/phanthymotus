"""Real callbacks, frozen pixels and inference JSON; no ROS, model or socket needed."""
import base64
import io
import json
import sys
import zlib
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

from test_vla_card import _Graph, _caps, _stub_ros_messages, make_card
from plugins.camera_bindings import resolve_cameras
from plugins.vla.plugin import Observation
from plugins.vla.providers.smolvla import SmolVLAProvider
from plugins.vla.providers.vla_cloud import VLACloudProvider


NAMES = ['top', 'left', 'right', 'rear']


def ports(n):
    views, mapping = [], {}
    for i, name in enumerate(NAMES[:n]):
        topic, ident = f'/test/view{i}', f'rig/camera-{i}'
        views.append(dict(topic=topic, format='image/png' if i % 2 else 'image/jpeg',
                          camera_info=dict(schema='motus.camera/1', id=ident, topic=topic)))
        mapping[topic] = dict(camera_id=ident, role=name, cam_key=name)
    return views, mapping


def pixels(i, fmt):
    buf = io.BytesIO()
    Image.new('RGB', (10 + i, 9 + i), (40 * (i + 1),) * 3).save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize('n', [1, 2, 4])
def test_role_pixels_survive_reversed_wires_and_callbacks(n, monkeypatch):
    _stub_ros_messages()
    views, mapping = ports(n)
    state = {'topic': '/test/state', 'format': 'state/joint'}
    wires = [state, *reversed(views)]
    graph = _Graph({w['topic']: ['std_msgs/msg/String' if w == state else 'sensor_msgs/msg/CompressedImage']
                    for w in wires})
    card = make_card(camera_map=mapping)
    card._capabilities = _caps(n_cameras=n, needs_state=True, camera_keys=NAMES[:n])
    card._binding, reason = card._bind_inputs(graph, [w['topic'] for w in wires], card._capabilities, wires)
    assert not reason, reason
    assert card._binding['cameras'] == resolve_cameras(views, mapping)
    callbacks = {topic: callback for _, topic, callback, _ in graph.subscribed}
    callbacks[state['topic']](NS(data=json.dumps({'values': [1], 'stamp_ns': 2_123_456_789})))
    originals = {}
    for i in reversed(range(n)):
        assert card.observation() is None
        topic = views[i]['topic']
        originals[i] = pixels(i, 'PNG' if i % 2 else 'JPEG')
        callbacks[topic](NS(data=originals[i], header=NS(stamp=NS(sec=2, nanosec=20+i))))
    obs = card.observation()
    assert list(obs.images) == sorted(NAMES[:n])
    assert obs.obs_stamps_ns == {'images': {k: 2_000_000_020+i for i, k in enumerate(NAMES[:n])},
                                 'state': 2_123_456_789}
    request = []
    cloud = VLACloudProvider({}, {'endpoint': 'http://local.invalid'})
    monkeypatch.setattr(cloud, '_send', lambda req: request.append(req) or {'actions': [[0.0], [0.0]]})
    card._provider = cloud
    first = card.next_command()
    assert first['obs_stamp_ms'] == obs.t_capture_ms == 2000 and 'obs_stamps_ns' not in first
    callbacks[state['topic']](NS(data=json.dumps({'values': [3], 'stamp_ns': 4_000_000_000})))
    second = card.next_command()
    assert second['obs_stamp_ms'] == first['obs_stamp_ms'] and 'obs_stamps_ns' not in second
    assert len(request) == 1 and request[0].selector == '/infer'
    wire = json.loads(request[0].data)['images']
    assert set(wire) == set(card._binding['cameras'])
    for i, name in enumerate(NAMES[:n]):
        data = base64.b64decode(wire[name])
        if not i % 2:
            assert data == originals[i]  # JPEG is not re-encoded
        with Image.open(io.BytesIO(data)) as result:
            assert result.format == 'JPEG' and result.size == (10+i, 9+i)
            assert result.getextrema() == ((40*(i+1), 40*(i+1)),)*3
    # A same-size cache with the wrong view is not an observation.
    card._images['unrelated'] = card._images.pop(NAMES[0])
    assert card.observation() is None


def test_missing_pillow_rejects_png_before_subscription_but_not_jpeg(monkeypatch):
    _stub_ros_messages()
    monkeypatch.setitem(sys.modules, 'PIL', None)
    monkeypatch.setitem(sys.modules, 'PIL.Image', None)
    wires, mapping = ports(2)
    topics = [w['topic'] for w in wires]
    graph = _Graph({topic: ['sensor_msgs/msg/CompressedImage'] for topic in topics})
    card = make_card(provider='vla_cloud', camera_map=mapping)
    caps = _caps(n_cameras=2, camera_keys=NAMES[:2])
    binding, reason = card._bind_inputs(graph, topics, caps, wires)
    assert binding is None and 'image/png' in reason and 'Pillow' in reason and not graph.subscribed
    wires[1]['format'] = 'image/jpeg'
    binding, reason = card._bind_inputs(graph, topics, caps, wires)
    assert binding and not reason and len(graph.subscribed) == 2


@pytest.mark.parametrize('provider, formats, depth_dds, error', [
    ('vla_cloud', {'top': 'image/jpeg', 'left': 'image/depth-zlib'}, 'CompressedImage', None),
    ('vla_cloud', None, 'CompressedImage', 'camera_formats'),
    ('vla_cloud', {'top': 'image/depth-zlib', 'left': 'image/jpeg'}, 'CompressedImage', 'camera_formats'),
    ('vla_cloud', {'top': 'image/jpeg', 'left': 'image/depth-zlib'}, 'Image', 'expected a compressed image'),
    ('mock', {'top': 'image/jpeg', 'left': 'image/depth-zlib'}, 'CompressedImage', 'requires vla_cloud'),
])
def test_cloud_depth_camera_requires_format_opt_in_and_preserves_bytes(provider, formats, depth_dds, error, monkeypatch):
    _stub_ros_messages()
    views, mapping = ports(2)
    views[1]['format'] = 'image/depth-zlib'
    rgb, depth = [view['topic'] for view in views]
    card = make_card(provider=provider, camera_map=mapping)
    declared = [port['format'] for port in card.get_tools()[0]['topic_in']]
    assert declared == ['image/jpeg', 'state/joint', 'image/png', 'image/depth-zlib']
    assert [port['format'] for port in make_card().get_tools()[0]['topic_in']] == declared
    assert resolve_cameras(views, mapping)['left']['format'] == 'image/depth-zlib'
    graph = _Graph({rgb: ['sensor_msgs/msg/CompressedImage'], depth: ['sensor_msgs/msg/' + depth_dds]})
    card._capabilities = _caps(n_cameras=2, camera_keys=NAMES[:2], camera_formats=formats)
    card._binding, reason = card._bind_inputs(graph, [rgb, depth], card._capabilities, views)
    if error:
        assert card._binding is None and error in reason
        assert not graph.subscribed
        return
    assert not reason, reason
    rgb_bytes = pixels(0, 'JPEG')
    depth_bytes = zlib.compress(b'\xe8\x03' * (640 * 480))
    for _, topic, callback, _ in graph.subscribed:
        assert callback(NS(data={rgb: rgb_bytes, depth: depth_bytes}[topic], header=NS(stamp=NS(sec=2, nanosec=0))))
    requests = []
    cloud = VLACloudProvider({}, {'endpoint': 'http://local.invalid'})
    monkeypatch.setattr(cloud, '_send', lambda req: (
        dict(card._capabilities, schema='motus.vla/1') if req.selector == '/capabilities'
        else requests.append(req) or {'actions': [[0.0]]}))
    assert cloud.capabilities()['camera_formats'] == formats
    cloud.infer(card.observation())
    request, = requests
    assert request.selector == '/infer'
    images = json.loads(request.data)['images']
    assert {key: base64.b64decode(data) for key, data in images.items()} == {'top': rgb_bytes, 'left': depth_bytes}
    for invalid in (rgb_bytes, pixels(0, 'PNG'), depth_bytes[:-1], depth_bytes + b'trailing',
                    zlib.compress(b'\0' * (640 * 480 * 2 + 1))):
        with pytest.raises(ValueError, match='complete image/depth-zlib'):
            cloud.infer(Observation(images={'top': rgb_bytes, 'left': invalid}))
    assert requests == [request]


def test_legacy_single_only_and_stable_declaration_without_a_map():
    wires, mapping = ports(2)
    bare = [{'topic': w['topic'], 'format': w['format']} for w in wires]
    assert resolve_cameras(bare[:1], legacy_single=True)['cam0']['id_source'] == 'legacy_single'
    assert 'cam0' in resolve_cameras(bare[:1], legacy_single=True, expected_keys=['cam0'])
    with pytest.raises(ValueError):
        resolve_cameras(bare[:1])  # recorder never falls back
    with pytest.raises(ValueError):
        resolve_cameras(bare, legacy_single=True)
    wires[0]['camera_info']['id'] = 'top'
    assert resolve_cameras(wires[:1])['top']['role'] == 'top'
    assert resolve_cameras(bare, mapping)['left']['camera_id'] == 'rig/camera-1'
    with pytest.raises(ValueError):
        resolve_cameras(bare[:1], mapping)  # declared required wire missing
    with pytest.raises(ValueError):
        resolve_cameras(wires, mapping)  # declaration and configured ID disagree


@pytest.mark.parametrize('count, keys', [(1, ['camera']), (3, None), (3, ['camera', 'camera_left', 'camera_right'])])
def test_canonical_camera_ids_use_their_own_suffix_not_wire_order(count, keys):
    _stub_ros_messages()
    wires, _ = ports(count)
    names = ['camera', 'camera_left', 'camera_right'][:count]
    for wire, name in zip(wires, names):
        wire['camera_info']['id'] = 'rig/serial/' + name
    graph = _Graph({w['topic']: ['sensor_msgs/msg/CompressedImage'] for w in wires})
    binding, reason = make_card()._bind_inputs(graph, [w['topic'] for w in reversed(wires)],
                                               _caps(n_cameras=count, camera_keys=keys), wires)
    assert not reason and binding['named_cameras']
    assert binding['images'] == {name: w['topic'] for name, w in zip(names, wires)}
    assert [binding['cameras'][name]['camera_id'] for name in names] == [w['camera_info']['id'] for w in wires]


@pytest.mark.parametrize('ident, keys', [
    ('rig/head', ['cam0']), ('rig/..', None), ('rig/', ['cam0']), ('front.cam', None), ('cam 0', ['cam0']),
])
def test_legacy_single_unmatched_suffix_keeps_identity_and_uses_cam0(ident, keys):
    _stub_ros_messages()
    wires, _ = ports(1)
    wires[0]['camera_info']['id'] = ident
    topic = wires[0]['topic']
    graph = _Graph({topic: ['sensor_msgs/msg/CompressedImage']})
    binding, reason = make_card()._bind_inputs(graph, [topic], _caps(n_cameras=1, camera_keys=keys), wires)
    assert not reason and binding['images'] == {'cam0': topic} and not binding['named_cameras']
    view = binding['cameras']['cam0']
    assert view['camera_id'] == view['role'] == ident and view['id_source'] == 'legacy_single'
    with pytest.raises(ValueError):
        resolve_cameras(wires, expected_keys=keys)  # no legacy fallback for other callers


@pytest.mark.parametrize('ident, keys', [
    ('rig/head', ['front']), ('rig/..', ['front']), ('cam 0', ['front']), (None, ['front']),
    ('rig/head', ['cam0', 'front']), (None, ['cam0', 'front']), (None, []),
])
def test_legacy_single_cannot_override_model_camera_keys(ident, keys):
    wires, _ = ports(1)
    if ident is None:
        del wires[0]['camera_info']
    else:
        wires[0]['camera_info']['id'] = ident
    with pytest.raises(ValueError, match='camera_map') as error:
        resolve_cameras(wires, legacy_single=True, expected_keys=keys)
    topic = wires[0]['topic']
    graph = _Graph({topic: ['sensor_msgs/msg/CompressedImage']})
    binding, reason = make_card()._bind_inputs(graph, [topic], _caps(n_cameras=1, camera_keys=keys), wires)
    assert binding is None and reason == str(error.value) and not graph.subscribed


@pytest.mark.parametrize('ids, keys', [
    (['rig/head', 'other/head'], None), (['rig/head', 'rig/..'], None),
    (['front.cam', 'left'], None), (['cam 0'], ['front', 'left']),
    (['rig/head', 'rig/right'], ['head', 'left']), (['head'], ['front']),
    (['rig/head'], 'head'), (['rig/head'], [{}]), (['rig/head'], ['head', 'head']),
])
def test_bad_camera_keys_never_silently_select_another_view(ids, keys):
    wires, _ = ports(len(ids))
    for wire, ident in zip(wires, ids):
        wire['camera_info']['id'] = ident
    graph = _Graph({w['topic']: ['sensor_msgs/msg/CompressedImage'] for w in wires})
    binding, reason = make_card()._bind_inputs(graph, [w['topic'] for w in wires],
                                               _caps(n_cameras=len(ids), camera_keys=keys), wires)
    assert binding is None and reason and not graph.subscribed


@pytest.mark.parametrize('bad', ['role', 'camera_id', 'cam_key', 'foreign_topic', 'traversal'])
def test_ambiguous_or_unsafe_bindings_fail(bad):
    wires, mapping = ports(2)
    a, b = mapping.values()
    if bad == 'foreign_topic':
        wires[0]['camera_info']['topic'] = wires[1]['topic']
    elif bad == 'traversal':
        a['cam_key'] = '../top'
    else:
        b[bad] = a[bad]
    with pytest.raises(ValueError):
        resolve_cameras(wires, mapping)


def test_required_names_must_match_even_when_camera_counts_match():
    wires, mapping = ports(2)
    g = _Graph({w['topic']: ['sensor_msgs/msg/CompressedImage'] for w in wires})
    c = make_card(camera_map=mapping)
    topics = [w['topic'] for w in wires]
    assert c._bind_inputs(g, topics, _caps(n_cameras=2, camera_keys=['top', 'rear']), wires)[0] is None
    assert c._bind_inputs(g, topics[:1], _caps(n_cameras=1), wires[:1])[0] is None
    assert g.subscribed == []


def test_smolvla_uses_training_keys_not_order_or_legacy_aliases(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', NS(as_tensor=lambda value: NS(to=lambda _: np.asarray(value))))
    policy = object.__new__(SmolVLAProvider)  # real _batch, no model loading
    policy._feature_map, policy._device = {}, 'cpu'
    policy._config = {'input_features': {f'observation.images.{k}': {} for k in ['top', 'left']}}
    obs = Observation(images={'left': pixels(1, 'PNG'), 'top': pixels(0, 'JPEG')}, named_cameras=True)
    batch = policy._batch(obs)
    for i, key in enumerate(['top', 'left']):
        image = batch['observation.images.' + key]
        assert np.unique(image).tolist() == pytest.approx([40 * (i+1) / 255])
        assert tuple(image.shape) == (3, 9+i, 10+i)
    policy._feature_map['left'] = 'observation.images.top'
    with pytest.raises(ValueError, match='conflicts'):
        policy._batch(obs)
