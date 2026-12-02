"""Check WebSocket delivery when a viewer is blocked in a send."""

import asyncio
import json
import pathlib
import sys
import zlib

import numpy as np
import pytest
from fastapi import WebSocketDisconnect

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))

from api import inspection  # noqa: E402


@pytest.mark.parametrize(('fmt', 'expected'), [
    ('image/depth-zlib', [b'first', b'newest']),
    ('data/json', [b'first', b'old', b'newest']),
])
def test_slow_viewer_delivery(monkeypatch, fmt, expected):
    topic = '/camera/test'
    monkeypatch.setattr(inspection, '_topic_registry', {topic: {'format': fmt}})
    monkeypatch.setattr(inspection, '_last_frame', {})
    monkeypatch.setattr(inspection, '_topic_queues', {})
    monkeypatch.setattr(inspection, '_ensure_primary_sub', lambda *_: None)

    async def exercise():
        first_send = asyncio.Event()
        allow_send = asyncio.Event()
        frames = []

        class SlowSocket:
            query_params = {}

            async def accept(self):
                pass

            async def send_text(self, payload):
                if payload.startswith('{'):
                    assert json.loads(payload)['type'] == 'meta'
                else:
                    await self.send_bytes(payload.encode())

            async def send_bytes(self, payload):
                frames.append(payload)
                if len(frames) == 1:
                    first_send.set()
                    await allow_send.wait()
                if len(frames) == len(expected):
                    raise WebSocketDisconnect()

        if fmt == 'image/depth-zlib':
            inspection._last_frame[topic] = b'first'
        push = inspection._push_factory(topic)
        viewer = asyncio.create_task(inspection.bus_ws(SlowSocket(), topic[1:]))
        if fmt == 'data/json':
            await asyncio.sleep(0)
            await push(b'first', fmt)
        await asyncio.wait_for(first_send.wait(), timeout=1)
        await push(b'old', fmt)
        await push(b'newest', fmt)
        allow_send.set()
        await asyncio.wait_for(viewer, timeout=1)

        assert frames == expected
        assert not inspection._topic_queues[topic]

    asyncio.run(exercise())


def test_depth_pacing_waits_before_taking_the_latest_frame(monkeypatch):
    topic = '/camera/test'
    fmt = 'image/depth-zlib'
    monkeypatch.setattr(inspection, '_topic_registry', {topic: {'format': fmt}})
    monkeypatch.setattr(inspection, '_last_frame', {topic: b'first'})
    monkeypatch.setattr(inspection, '_topic_queues', {})
    monkeypatch.setattr(inspection, '_ensure_primary_sub', lambda *_: None)

    async def exercise():
        pacing = asyncio.Event()
        allow_next = asyncio.Event()
        sent = []
        waits = []
        push = inspection._push_factory(topic)

        async def wait_for_send_slot(delay):
            waits.append(delay)
            pacing.set()
            await allow_next.wait()

        monkeypatch.setattr(inspection.asyncio, 'sleep', wait_for_send_slot)

        class Socket:
            query_params = {}

            async def accept(self):
                pass

            async def send_text(self, _payload):
                pass

            async def send_bytes(self, payload):
                sent.append(payload)
                if len(sent) == 1:
                    await push(b'old', fmt)
                else:
                    raise WebSocketDisconnect()

        relay = asyncio.create_task(inspection.bus_ws(Socket(), topic[1:]))
        try:
            await asyncio.wait_for(pacing.wait(), timeout=1)
            assert inspection._topic_queues[topic][0].qsize() == 1
            await push(b'newest', fmt)
            allow_next.set()
            await asyncio.wait_for(relay, timeout=1)
        finally:
            relay.cancel()
        assert sent == [b'first', b'newest']
        assert len(waits) == 1
        assert 0 < waits[0] <= inspection._DEPTH_WS_INTERVAL_S + 1e-6

    asyncio.run(exercise())


@pytest.mark.parametrize('compact', [False, True])
def test_depth_view_is_opt_in_and_keeps_sampled_millimetres(monkeypatch, compact):
    topic = '/camera/test'
    fmt = 'image/depth-zlib'
    depth = np.arange(640 * 480, dtype='<u2').reshape(480, 640)
    original = zlib.compress(depth.tobytes(), 1)
    monkeypatch.setattr(inspection, '_topic_registry', {topic: {'format': fmt}})
    monkeypatch.setattr(inspection, '_last_frame', {topic: original})
    monkeypatch.setattr(inspection, '_topic_queues', {})
    monkeypatch.setattr(inspection, '_ensure_primary_sub', lambda *_: None)
    received = []

    class Viewer:
        query_params = {'depth_view': 'compact'} if compact else {}

        async def accept(self):
            pass

        async def send_text(self, _payload):
            pass

        async def send_bytes(self, payload):
            received.append(payload)
            raise WebSocketDisconnect()

    asyncio.run(inspection.bus_ws(Viewer(), topic[1:]))

    if compact:
        display = np.frombuffer(zlib.decompress(received[0]), dtype='<u2').reshape(192, 256)
        np.testing.assert_array_equal(display, depth[np.ix_(np.arange(192) * 5 // 2,
                                                             np.arange(256) * 5 // 2)])
    else:
        assert received == [original]
