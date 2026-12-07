"""Slow skeleton viewers recover to the latest pose; audio remains ordered.

Extract the actual relay functions so these transport tests need neither ROS
nor the application database/FastAPI dependency graph.
"""
import ast
import asyncio
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

SRC = Path(__file__).resolve().parents[1] / 'src'


def load_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    assert len(functions) == len(names)
    for node in functions:
        node.decorator_list = []
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)


class SkeletonRelayTests(unittest.IsolatedAsyncioTestCase):
    def relay(self, fmt='sensor/skeleton'):
        namespace = dict(asyncio=asyncio, json=json, time=time,
                         fastapi=SimpleNamespace(WebSocket=object, WebSocketDisconnect=ConnectionError),
                         _last_frame={}, _topic_queues={}, _topic_registry={'/joints': {'format': fmt}},
                         _ensure_primary_sub=lambda *args: None)
        load_functions(SRC / 'api/inspection.py', {'_push_factory', 'bus_ws'}, namespace)
        return namespace

    async def test_slow_websocket_sends_latest_pose_after_a_stall(self):
        relay = self.relay()
        entered, release = asyncio.Event(), asyncio.Event()
        frames = []
        class WebSocket:
            async def accept(self): pass
            async def send_text(self, data):
                if data.startswith('{'): return  # Initial meta envelope.
                frames.append(data)
                if len(frames) == 1:
                    entered.set()
                    await release.wait()
                else:
                    raise ConnectionError('test consumer disconnected')
        task = asyncio.create_task(relay['bus_ws'](WebSocket(), 'joints'))
        try:
            while not relay['_topic_queues'].get('/joints'):
                await asyncio.sleep(0)
            queue = relay['_topic_queues']['/joints'][0]
            self.assertEqual(1, queue.maxsize)
            push = relay['_push_factory']('/joints')
            await push(b'pose0', 'sensor/skeleton')
            await asyncio.wait_for(entered.wait(), 1)
            for i in range(1, 100):
                await push(f'pose{i}'.encode(), 'sensor/skeleton')
            self.assertEqual(1, queue.qsize())
            release.set()
            await asyncio.wait_for(task, 1)
            self.assertEqual(['pose0', 'pose99'], frames)
            self.assertEqual(b'pose99', relay['_last_frame']['/joints'])
            self.assertEqual([], relay['_topic_queues']['/joints'])
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_pending_shutdown_is_not_replaced_with_a_pose(self):
        relay = self.relay()
        queue = asyncio.Queue(maxsize=1)
        relay['_topic_queues']['/joints'] = [queue]
        queue.put_nowait(None)
        await relay['_push_factory']('/joints')(b'pose', 'sensor/skeleton')
        self.assertIsNone(queue.get_nowait())

    async def test_audio_keeps_order_instead_of_replacing_old_chunks(self):
        relay = self.relay('audio/pcm-16k')
        queue = asyncio.Queue(maxsize=2)
        relay['_topic_queues']['/joints'] = [queue]
        push = relay['_push_factory']('/joints')
        for chunk in (b'first', b'second', b'third'):
            await push(chunk, 'audio/pcm-16k')
        self.assertEqual([b'first', b'second'], [queue.get_nowait(), queue.get_nowait()])

    async def test_fast_consumer_still_receives_every_pose(self):
        relay = self.relay()
        queue = asyncio.Queue(maxsize=1)
        relay['_topic_queues']['/joints'] = [queue]
        push = relay['_push_factory']('/joints')
        for i in range(20):
            pose = str(i).encode()
            await push(pose, 'sensor/skeleton')
            self.assertEqual(pose, queue.get_nowait())

    async def test_only_skeleton_dds_subscription_uses_depth_one(self):
        for fmt, depth in [('sensor/skeleton', 1), ('audio/pcm-16k', 20), ('data/json', 20)]:
            node = Mock()
            namespace = dict(asyncio=asyncio, threading=threading, sys=__import__('sys'),
                             QoSProfile=lambda **kwargs: kwargs,
                             ReliabilityPolicy=SimpleNamespace(BEST_EFFORT='best_effort'),
                             HistoryPolicy=SimpleNamespace(KEEP_LAST='keep_last'),
                             DurabilityPolicy=SimpleNamespace(VOLATILE='volatile'),
                             _HAS_RCLPY=True, _running=True, _node_main=node, _executor=None,
                             _loop=asyncio.get_running_loop(), _lock=threading.Lock(),
                             _last_seen={}, _subs={}, unsubscribe=lambda key: None,
                             _resolve_msg_type=lambda fmt: object)
            load_functions(SRC / 'ros2_bridge.py', {'_low_lat_qos', 'subscribe'}, namespace)
            namespace['subscribe']('driver', '/joints', fmt, asyncio.get_running_loop(), Mock())
            self.assertEqual(depth, node.create_subscription.call_args.args[3]['depth'])


if __name__ == '__main__':
    unittest.main()
