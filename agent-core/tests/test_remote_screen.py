"""Comprehensive unit, contract, and integration tests for remote_screen."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib
import json
import os
import pathlib
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

AGENT_CORE_DIR = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = AGENT_CORE_DIR / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import remote_screen  # noqa: E402


class _FakeWebSocket:
    """In-memory WebSocket double capturing all JSON frames sent by ScreenHub."""

    def __init__(self, fail_send: bool = False) -> None:
        self.sent: list[dict] = []
        self.fail_send = fail_send

    async def send_json(self, payload: dict) -> None:
        if self.fail_send:
            raise RuntimeError('socket closed')
        self.sent.append(payload)


def _run(coro):
    return asyncio.run(coro)


class _HubTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.hub = remote_screen.ScreenHub()
        self.hub._pair_code_override = ''

    async def _attach_web(self, screen_id: str = 'WEB-1', name: str = '客厅大屏', code: str = '', token: str = ''):
        ws = _FakeWebSocket()
        entry, err = await self.hub.attach_ws(ws, screen_id=screen_id, name=name, code=code, token=token)
        return ws, entry, err

    async def _connect_web(self, screen_id: str = 'WEB-1', name: str = '客厅大屏'):
        ws, entry, err = await self._attach_web(screen_id=screen_id, name=name)
        self.assertEqual(err, '')
        self.assertIsNotNone(entry)
        res = await self.hub.connect(screen_id)
        self.assertTrue(res['ok'], res)
        return ws, entry


class NormalizeScreenIdTest(unittest.TestCase):
    def test_strips_qr_prefix_case_insensitively(self) -> None:
        self.assertEqual(remote_screen.normalize_screen_id('motus-screen:PC-A1B2'), 'PC-A1B2')
        self.assertEqual(remote_screen.normalize_screen_id('  MOTUS-SCREEN:  room_1  '), 'room_1')

    def test_sanitizes_special_chars_and_truncates(self) -> None:
        self.assertEqual(remote_screen.normalize_screen_id('my screen/01!'), 'my-screen-01')
        long_id = 'a' * 80
        self.assertEqual(len(remote_screen.normalize_screen_id(long_id)), 48)


class ExplicitConnectAndDisambiguationTest(_HubTestCase):
    def test_display_actions_never_hijack_standby_screens(self) -> None:
        async def scenario():
            # No screens at all
            res = await self.hub.roll_dice({})
            self.assertFalse(res['ok'])
            self.assertEqual(res['error'], 'no_screen_connected')

            # Attach a standby web screen & a standby PC agent
            ws, _, err = await self._attach_web('WEB-STBY', '待机电视')
            self.assertEqual(err, '')
            reg = await self.hub.register_pc_agent(name='办公电脑', screen_id='PC-STBY')
            self.assertTrue(reg['ok'])

            for action, kwargs in (
                ('roll_dice', {}),
                ('rps', {'move': 'rock'}),
                ('draw', {'min': 1, 'max': 10}),
                ('show_text', {'title': 'hi'}),
                ('show_media', {'qr_text': 'https://example.com'}),
                ('clear', {}),
            ):
                r = await self.hub.dispatch(action, kwargs)
                self.assertFalse(r['ok'], (action, r))
                self.assertEqual(r['error'], 'no_screen_connected')
                self.assertEqual(len(r['available_screens']), 2)

                # Explicit standby target is also rejected
                r2 = await self.hub.dispatch(action, {**kwargs, 'screen_id': 'WEB-STBY'})
                self.assertFalse(r2['ok'])
                self.assertEqual(r2['error'], 'screen_not_connected')

            # Standby WS only received the initial hello frame
            self.assertEqual([m['type'] for m in ws.sent], ['hello'])

        _run(scenario())

    def test_connect_validation_and_qr_prefix_usage(self) -> None:
        async def scenario():
            ws, _, _ = await self._attach_web('TV-01', '会议室')
            await self._attach_web('TV-02', '会议室')

            # Missing target
            r_empty = await self.hub.connect()
            self.assertFalse(r_empty['ok'])
            self.assertEqual(r_empty['error'], 'screen_id_required')
            self.assertEqual(len(r_empty['available_screens']), 2)

            # Ambiguous duplicate name
            r_amb = await self.hub.connect(name='会议室')
            self.assertFalse(r_amb['ok'])
            self.assertEqual(r_amb['error'], 'ambiguous_name')

            # Unknown screen
            r_missing = await self.hub.connect('NO-SUCH-ID')
            self.assertFalse(r_missing['ok'])
            self.assertEqual(r_missing['error'], 'not_found')

            # QR payload prefix accepted by connect, display, and disconnect
            r_ok = await self.hub.connect('motus-screen:TV-01')
            self.assertTrue(r_ok['ok'])
            self.assertEqual(r_ok['screen_id'], 'TV-01')

            r_text = await self.hub.show_text({'screen_id': 'motus-screen:TV-01', 'title': '欢迎'})
            self.assertTrue(r_text['ok'])
            self.assertEqual(ws.sent[-1]['type'], 'scene')

            r_disc = await self.hub.disconnect('motus-screen:TV-01')
            self.assertTrue(r_disc['ok'])
            self.assertEqual(r_disc['count'], 1)

        _run(scenario())

    def test_multi_screen_disambiguation(self) -> None:
        async def scenario():
            ws1, _ = await self._connect_web('S1', '左屏')
            ws2, _ = await self._connect_web('S2', '右屏')

            r_multi = await self.hub.show_text({'title': '广播?'})
            self.assertFalse(r_multi['ok'])
            self.assertEqual(r_multi['error'], 'multiple_screens_connected')
            self.assertEqual(len(r_multi['connected_screens']), 2)

            # Specifying by screen_id targets only S1
            before2 = len(ws2.sent)
            r1 = await self.hub.show_text({'screen_id': 'S1', 'title': '仅左屏'})
            self.assertTrue(r1['ok'])
            self.assertEqual(ws1.sent[-1]['scene']['title'], '仅左屏')
            self.assertEqual(len(ws2.sent), before2)

            # Specifying by unique name targets only S2
            before1 = len(ws1.sent)
            r2 = await self.hub.show_text({'name': '右屏', 'title': '仅右屏'})
            self.assertTrue(r2['ok'])
            self.assertEqual(ws2.sent[-1]['scene']['title'], '仅右屏')
            self.assertEqual(len(ws1.sent), before1)

        _run(scenario())


class WebScreenLifecycleTest(_HubTestCase):
    def test_web_attach_rename_connect_disconnect_detach(self) -> None:
        async def scenario():
            ws, entry, err = await self._attach_web('WEB-9', '初始名称')
            self.assertEqual(err, '')
            self.assertEqual(entry.mode, 'web')
            self.assertEqual(entry.state, 'standby')

            hello = ws.sent[0]
            self.assertEqual(hello['type'], 'hello')
            self.assertEqual(hello['screen_id'], 'WEB-9')
            self.assertEqual(hello['qr_payload'], 'motus-screen:WEB-9')
            self.assertIsNone(hello['scene'])
            self.assertTrue(hello['display_token'])

            # Rename over WS
            await self.hub.handle_ws_client_message(entry, {'type': 'rename', 'name': '展厅大屏'})
            self.assertEqual(entry.name, '展厅大屏')
            self.assertEqual(ws.sent[-1]['type'], 'meta')
            self.assertEqual(ws.sent[-1]['name'], '展厅大屏')

            # Connect by new name
            res = await self.hub.connect(name='展厅大屏')
            self.assertTrue(res['ok'])
            self.assertEqual(entry.state, 'connected')
            self.assertEqual(ws.sent[-1]['type'], 'connected')
            self.assertEqual(ws.sent[-1]['scene']['kind'], 'ready')

            # Accumulate RPS score & draw pool, then disconnect
            await self.hub.rps({'move': 'rock', 'player_move': 'scissors'})
            await self.hub.draw({'items': ['A', 'B'], 'no_repeat': True})
            self.assertEqual(entry.rps_score['robot'], 1)
            self.assertIn('default', entry.draw_pools)

            disc = await self.hub.disconnect('WEB-9')
            self.assertTrue(disc['ok'])
            self.assertEqual(entry.state, 'standby')
            self.assertIsNone(entry.current_scene)
            self.assertEqual(entry.rps_score, {'robot': 0, 'player': 0, 'draw': 0})
            self.assertEqual(entry.draw_pools, {})
            self.assertEqual(ws.sent[-1]['type'], 'disconnected')
            self.assertFalse(ws.sent[-1]['autoclose'])

            # Detach removes web screen completely
            await self.hub.detach_ws(entry, ws)
            listing = await self.hub.list_screens()
            self.assertEqual(listing['total_count'], 0)

        _run(scenario())


class PcAgentLifecycleTest(_HubTestCase):
    def test_register_poll_open_connect_close_unregister(self) -> None:
        async def scenario():
            reg = await self.hub.register_pc_agent(
                name='会议室主机',
                screen_id='PC-CONF',
                platform='windows',
                browser='msedge',
            )
            self.assertTrue(reg['ok'])
            self.assertEqual(reg['screen_id'], 'PC-CONF')
            self.assertEqual(reg['state'], 'standby')
            agent_token = reg['agent_token']

            # Bad token rejected on poll/status/unregister
            bad_poll = await self.hub.poll_pc_agent('PC-CONF', 'wrong-token', timeout_s=0.2)
            self.assertEqual(bad_poll['error'], 'unauthorized')
            bad_status = await self.hub.report_pc_agent_status('PC-CONF', 'wrong-token', status='closed')
            self.assertEqual(bad_status['error'], 'unauthorized')
            bad_unreg = await self.hub.unregister_pc_agent('PC-CONF', 'wrong-token')
            self.assertEqual(bad_unreg['error'], 'unauthorized')

            # Idle poll times out cleanly with command=None
            idle = await self.hub.poll_pc_agent('PC-CONF', agent_token, timeout_s=0.2)
            self.assertTrue(idle['ok'])
            self.assertIsNone(idle['command'])

            # Concurrently run connect() while simulated PC agent polls and launches browser WS
            ws = _FakeWebSocket()
            opened_cmds: list[dict] = []

            async def pc_agent_worker():
                p = await self.hub.poll_pc_agent('PC-CONF', agent_token, timeout_s=2.0)
                cmd = p['command']
                opened_cmds.append(cmd)
                self.assertEqual(cmd['cmd'], 'open')
                self.assertIn('/screen?', cmd['path'])
                self.assertIn('autoclose=1', cmd['path'])
                # Extract display_token from path query
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(cmd['path']).query)
                disp_tok = qs['token'][0]
                self.assertNotEqual(disp_tok, agent_token)

                entry, err = await self.hub.attach_ws(ws, screen_id='PC-CONF', token=disp_tok)
                self.assertEqual(err, '')
                self.assertEqual(entry.state, 'connected')

            agent_task = asyncio.create_task(pc_agent_worker())
            conn = await self.hub.connect('PC-CONF', timeout_s=3.0)
            await agent_task

            self.assertTrue(conn['ok'])
            self.assertTrue(conn['browser_ready'])
            self.assertEqual(conn['state'], 'connected')
            self.assertEqual(len(opened_cmds), 1)

            # Second connect while already connected is idempotent
            conn2 = await self.hub.connect('PC-CONF')
            self.assertTrue(conn2['ok'])
            self.assertTrue(conn2.get('already_connected'))

            # Disconnect queues close command & sets autoclose=True for WS
            disc = await self.hub.disconnect('PC-CONF')
            self.assertTrue(disc['ok'])
            self.assertTrue(ws.sent[-1]['autoclose'])

            close_poll = await self.hub.poll_pc_agent('PC-CONF', agent_token, timeout_s=1.0)
            self.assertEqual(close_poll['command']['cmd'], 'close')

            # Detach browser WS leaves PC agent registered in standby
            entry = self.hub._screens['PC-CONF']
            await self.hub.detach_ws(entry, ws)
            listing = await self.hub.list_screens()
            self.assertEqual(listing['total_count'], 1)
            self.assertEqual(listing['screens'][0]['state'], 'standby')
            self.assertTrue(listing['screens'][0]['agent_online'])

            # Unregister removes PC agent cleanly
            unreg = await self.hub.unregister_pc_agent('PC-CONF', agent_token)
            self.assertTrue(unreg['ok'])
            listing2 = await self.hub.list_screens()
            self.assertEqual(listing2['total_count'], 0)

        _run(scenario())

    def test_pc_agent_browser_launch_error_and_manual_close(self) -> None:
        async def scenario():
            reg = await self.hub.register_pc_agent(name='无浏览器主机', screen_id='PC-ERR')
            token = reg['agent_token']

            async def fail_launch():
                p = await self.hub.poll_pc_agent('PC-ERR', token, timeout_s=2.0)
                self.assertEqual(p['command']['cmd'], 'open')
                await self.hub.report_pc_agent_status(
                    'PC-ERR', token, status='error', error='未找到 Edge 或 Chrome 浏览器',
                )

            task = asyncio.create_task(fail_launch())
            conn = await self.hub.connect('PC-ERR', timeout_s=2.0)
            await task

            self.assertFalse(conn['ok'])
            self.assertEqual(conn['error'], 'browser_launch_failed')
            self.assertIn('未找到', conn['message'])
            self.assertEqual(self.hub._screens['PC-ERR'].state, 'standby')

            # Timeout path when browser is slow
            conn_slow = await self.hub.connect('PC-ERR', timeout_s=0.2)
            self.assertTrue(conn_slow['ok'])
            self.assertFalse(conn_slow['browser_ready'])
            self.assertEqual(conn_slow['state'], 'connecting')

            # Late browser attach completes transition to connected, then manual Alt+F4 returns to standby
            ws = _FakeWebSocket()
            entry = self.hub._screens['PC-ERR']
            attached, err = await self.hub.attach_ws(ws, screen_id='PC-ERR', token=entry.display_token)
            self.assertEqual(err, '')
            self.assertEqual(attached.state, 'connected')

            await self.hub.detach_ws(attached, ws)
            self.assertEqual(attached.state, 'standby')
            self.assertIsNone(attached.current_scene)

        _run(scenario())

    def test_stale_pc_agent_is_pruned(self) -> None:
        async def scenario():
            await self.hub.register_pc_agent(name='旧电脑', screen_id='PC-OLD')
            self.hub._screens['PC-OLD'].agent_last_seen = time.time() - (remote_screen.AGENT_STALE_S + 5)
            listing = await self.hub.list_screens()
            self.assertEqual(listing['total_count'], 0)

        _run(scenario())


class SceneActionsTest(_HubTestCase):
    def test_roll_dice_valid_and_bounds(self) -> None:
        async def scenario():
            ws, _ = await self._connect_web('S-DICE', '骰子屏')

            r = await self.hub.roll_dice({'count': 3, 'sides': 20, 'duration_ms': 99999, 'title': 'D20检定'})
            self.assertTrue(r['ok'])
            self.assertEqual(len(r['values']), 3)
            self.assertTrue(all(1 <= v <= 20 for v in r['values']))
            self.assertEqual(r['total'], sum(r['values']))
            self.assertEqual(r['duration_ms'], 6000)

            scene = ws.sent[-1]['scene']
            self.assertEqual(scene['kind'], 'dice')
            self.assertEqual(scene['values'], r['values'])
            self.assertEqual(scene['total'], r['total'])
            self.assertEqual(scene['title'], 'D20检定')

            for bad_args, expected_err in (
                ({'count': 0}, 'invalid_count'),
                ({'count': 7}, 'invalid_count'),
                ({'sides': 1}, 'invalid_sides'),
                ({'sides': 101}, 'invalid_sides'),
                ({'count': 'two'}, 'invalid_arguments'),
            ):
                bad = await self.hub.roll_dice(bad_args)
                self.assertFalse(bad['ok'])
                self.assertEqual(bad['error'], expected_err)

        _run(scenario())

    def test_rps_outcomes_aliases_and_scoreboard(self) -> None:
        async def scenario():
            ws, _ = await self._connect_web('S-RPS', '猜拳屏')

            # Robot wins: rock beats scissors (using Chinese aliases)
            r1 = await self.hub.rps({'move': '石头', 'player_move': '剪刀'})
            self.assertTrue(r1['ok'])
            self.assertEqual(r1['outcome'], 'robot_win')
            self.assertEqual(r1['score'], {'robot': 1, 'player': 0, 'draw': 0})

            # Player wins: paper beats rock
            r2 = await self.hub.rps({'move': 'r', 'player_move': '布'})
            self.assertEqual(r2['outcome'], 'player_win')
            self.assertEqual(r2['score'], {'robot': 1, 'player': 1, 'draw': 0})

            # Draw
            r3 = await self.hub.rps({'move': 'scissors', 'player_move': 's'})
            self.assertEqual(r3['outcome'], 'draw')
            self.assertEqual(r3['score'], {'robot': 1, 'player': 1, 'draw': 1})

            # Solo robot move leaves outcome None and score unchanged
            r4 = await self.hub.rps({})
            self.assertTrue(r4['ok'])
            self.assertIn(r4['move'], ('rock', 'paper', 'scissors'))
            self.assertIsNone(r4['outcome'])
            self.assertEqual(r4['score'], {'robot': 1, 'player': 1, 'draw': 1})

            # reset_score zeroes before scoring current round
            r5 = await self.hub.rps({'move': 'paper', 'player_move': 'rock', 'reset_score': True})
            self.assertEqual(r5['outcome'], 'robot_win')
            self.assertEqual(r5['score'], {'robot': 1, 'player': 0, 'draw': 0})

            scene = ws.sent[-1]['scene']
            self.assertEqual(scene['kind'], 'rps')
            self.assertEqual(scene['move_zh'], '布')
            self.assertEqual(scene['player_move_zh'], '石头')

            # Invalid moves
            self.assertEqual((await self.hub.rps({'move': 'lizard'}))['error'], 'invalid_move')
            self.assertEqual((await self.hub.rps({'player_move': 'spock'}))['error'], 'invalid_player_move')

        _run(scenario())

    def test_draw_number_range_and_no_repeat_pool(self) -> None:
        async def scenario():
            await self._connect_web('S-DRAW', '抽奖屏')

            seen = set()
            for expected_rem in (2, 0):
                r = await self.hub.draw({
                    'min': 10, 'max': 13, 'count': 2, 'no_repeat': True, 'pool_name': 'nums',
                })
                self.assertTrue(r['ok'])
                self.assertEqual(r['remaining'], expected_rem)
                for w in r['winners']:
                    self.assertTrue(10 <= w <= 13)
                    self.assertNotIn(w, seen)
                    seen.add(w)
            self.assertEqual(seen, {10, 11, 12, 13})

            # Exhausted pool rejects next draw
            exhausted = await self.hub.draw({
                'min': 10, 'max': 13, 'count': 1, 'no_repeat': True, 'pool_name': 'nums',
            })
            self.assertFalse(exhausted['ok'])
            self.assertEqual(exhausted['error'], 'pool_exhausted')
            self.assertEqual(exhausted['remaining'], 0)

            # reset_pool refills pool
            refilled = await self.hub.draw({
                'min': 10, 'max': 13, 'count': 1, 'no_repeat': True, 'reset_pool': True, 'pool_name': 'nums',
            })
            self.assertTrue(refilled['ok'])
            self.assertEqual(refilled['remaining'], 3)

            # Validation errors
            self.assertEqual((await self.hub.draw({'min': 10, 'max': 5}))['error'], 'invalid_range')
            self.assertEqual((await self.hub.draw({'min': 1, 'max': 2_000_000}))['error'], 'range_too_large')
            self.assertEqual(
                (await self.hub.draw({'min': 1, 'max': 20_000, 'no_repeat': True}))['error'],
                'range_too_large_for_pool',
            )
            self.assertEqual((await self.hub.draw({'count': 25}))['error'], 'invalid_count')

        _run(scenario())

    def test_draw_items_pool_exhaustion_and_reset(self) -> None:
        async def scenario():
            ws, _ = await self._connect_web('S-ITEMS', '奖品屏')

            prizes = ['一等奖', '二等奖', '三等奖']
            drawn = []
            for i in range(3):
                r = await self.hub.draw({'items': prizes, 'count': 1, 'no_repeat': True, 'pool_name': 'prizes'})
                self.assertTrue(r['ok'])
                self.assertEqual(r['remaining'], 2 - i)
                drawn.extend(r['winners'])
            self.assertEqual(set(drawn), set(prizes))

            scene = ws.sent[-1]['scene']
            self.assertEqual(scene['kind'], 'draw')
            self.assertEqual(scene['mode'], 'items')

            ex = await self.hub.draw({'items': prizes, 'count': 1, 'no_repeat': True, 'pool_name': 'prizes'})
            self.assertEqual(ex['error'], 'pool_exhausted')

            reset = await self.hub.draw({
                'items': prizes, 'count': 2, 'no_repeat': True, 'reset_pool': True, 'pool_name': 'prizes',
            })
            self.assertTrue(reset['ok'])
            self.assertEqual(reset['remaining'], 1)

            # Invalid items
            self.assertEqual((await self.hub.draw({'items': []}))['error'], 'invalid_items')
            self.assertEqual((await self.hub.draw({'items': ['   ']}))['error'], 'invalid_items')
            self.assertEqual((await self.hub.draw({'items': ['x'] * 501}))['error'], 'too_many_items')

            # Comma / Chinese-comma separated string items supported for canvas card usability
            r_str = await self.hub.draw({'items': '张三, 李四，王五', 'count': 2})
            self.assertTrue(r_str['ok'])
            self.assertEqual(len(r_str['winners']), 2)
            self.assertTrue(set(r_str['winners']).issubset({'张三', '李四', '王五'}))

        _run(scenario())

    def test_show_text_countdown_and_clear(self) -> None:
        async def scenario():
            ws, _ = await self._connect_web('S-TEXT', '公告屏')

            r = await self.hub.show_text({
                'title': '会议即将开始',
                'subtitle': '请入座',
                'theme': 'gold',
                'countdown_s': 90,
            })
            self.assertTrue(r['ok'])
            scene = ws.sent[-1]['scene']
            self.assertEqual(scene['kind'], 'text')
            self.assertEqual(scene['theme'], 'gold')
            self.assertIsInstance(scene['countdown_end_ms'], int)
            self.assertGreater(scene['countdown_end_ms'], int(time.time() * 1000))

            # Unknown theme falls back to dark
            await self.hub.show_text({'title': 'hi', 'theme': 'neon-invalid'})
            self.assertEqual(ws.sent[-1]['scene']['theme'], 'dark')

            # Empty content and bad countdown rejected
            self.assertEqual((await self.hub.show_text({}))['error'], 'empty_content')
            self.assertEqual((await self.hub.show_text({'title': 'x', 'countdown_s': 'bad'}))['error'], 'invalid_countdown')

            # Clear keeps screen connected and pushes ready scene
            c = await self.hub.clear({})
            self.assertTrue(c['ok'])
            self.assertEqual(ws.sent[-1]['scene']['kind'], 'ready')
            self.assertEqual(self.hub._screens['S-TEXT'].state, 'connected')

        _run(scenario())

    def test_show_media_sandbox_and_url_validation(self) -> None:
        async def scenario():
            ws, _ = await self._connect_web('S-MEDIA', '媒体屏')

            # Valid local PNG inside system temp dir
            with tempfile.TemporaryDirectory() as tmpdir:
                png_path = pathlib.Path(tmpdir) / 'sample.png'
                png_bytes = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32
                png_path.write_bytes(png_bytes)

                r = await self.hub.show_media({'image_path': str(png_path), 'title': '海报', 'caption': '扫码'})
                self.assertTrue(r['ok'])
                self.assertTrue(r['has_image'])
                media_url = ws.sent[-1]['scene']['image_url']
                self.assertTrue(media_url.startswith('/screen/media/'))
                media_id = media_url.rsplit('/', 1)[-1]
                item = self.hub.get_media(media_id)
                self.assertIsNotNone(item)
                self.assertEqual(item.data, png_bytes)
                self.assertEqual(item.content_type, 'image/png')

                # Local path passed directly via image_url is also accepted & served through /screen/media/
                r_via_url = await self.hub.show_media({'image_url': str(png_path), 'title': '本地直传'})
                self.assertTrue(r_via_url['ok'])
                self.assertTrue(r_via_url['has_image'])
                self.assertFalse(r_via_url['has_video'])
                self.assertEqual(r_via_url['media_type'], 'image')
                self.assertTrue(ws.sent[-1]['scene']['image_url'].startswith('/screen/media/'))

                # Local .mp4 video via media_file AND via media_url registers file-backed MediaItem (not in RAM)
                mp4_path = pathlib.Path(tmpdir) / 'demo.mp4'
                mp4_bytes = b'\x00\x00\x00\x18ftypmp42' + b'\x00' * 40
                mp4_path.write_bytes(mp4_bytes)
                for field_name in ('media_file', 'media_url'):
                    r_vid = await self.hub.show_media({field_name: str(mp4_path), 'title': '演示视频'})
                    self.assertTrue(r_vid['ok'], (field_name, r_vid))
                    self.assertEqual(r_vid['media_type'], 'video')
                    self.assertTrue(r_vid['has_video'])
                    self.assertFalse(r_vid['has_image'])
                    vid_scene = ws.sent[-1]['scene']
                    self.assertEqual(vid_scene['media_type'], 'video')
                    self.assertIsNone(vid_scene['image_url'])
                    self.assertTrue(vid_scene['video_url'].startswith('/screen/media/'))
                    self.assertEqual(vid_scene['media_url'], vid_scene['video_url'])
                    vid_id = vid_scene['video_url'].rsplit('/', 1)[-1]
                    vid_item = self.hub.get_media(vid_id)
                    self.assertIsNotNone(vid_item)
                    self.assertEqual(vid_item.file_path, mp4_path.resolve())
                    self.assertIsNone(vid_item.data)
                    self.assertEqual(vid_item.content_type, 'video/mp4')

                # Reject unsupported extension inside allowed dir
                txt_path = pathlib.Path(tmpdir) / 'secret.txt'
                txt_path.write_text('secret', encoding='utf-8')
                r_ext = await self.hub.show_media({'image_path': str(txt_path)})
                self.assertFalse(r_ext['ok'])
                self.assertEqual(r_ext['error'], 'invalid_image_path')

                # Reject empty file
                empty_png = pathlib.Path(tmpdir) / 'empty.png'
                empty_png.write_bytes(b'')
                r_empty = await self.hub.show_media({'image_path': str(empty_png)})
                self.assertFalse(r_empty['ok'])
                self.assertEqual(r_empty['error'], 'invalid_image_path')

                # Reject path traversal escaping allowed root (even for a real .png)
                outside_dir = pathlib.Path(tmpdir) / 'outside'
                allowed_dir = pathlib.Path(tmpdir) / 'allowed'
                outside_dir.mkdir()
                allowed_dir.mkdir()
                escaped_png = outside_dir / 'secret.png'
                escaped_png.write_bytes(png_bytes)
                traversal_path = str(allowed_dir / '..' / 'outside' / 'secret.png')
                with (
                    mock.patch.object(remote_screen, 'ALLOWED_LOCAL_MEDIA_ROOTS', (str(allowed_dir),)),
                    mock.patch('tempfile.gettempdir', return_value=str(allowed_dir)),
                ):
                    r_trav = await self.hub.show_media({'image_path': traversal_path})
                    self.assertFalse(r_trav['ok'])
                    self.assertEqual(r_trav['error'], 'invalid_image_path')
                    self.assertIn('/work or /tmp', r_trav['message'])

                    # Same traversal passed via image_url / media_file / media_url is also rejected
                    for bad_field in ('image_url', 'media_file', 'media_url'):
                        r_trav_url = await self.hub.show_media({bad_field: traversal_path})
                        self.assertFalse(r_trav_url['ok'], bad_field)
                        self.assertEqual(r_trav_url['error'], 'invalid_image_path', bad_field)

                # Reject file outside allowed roots directly
                outside_file = pathlib.Path(__file__).resolve()
                r_outside = await self.hub.show_media({'image_path': str(outside_file)})
                self.assertFalse(r_outside['ok'])
                self.assertEqual(r_outside['error'], 'invalid_image_path')

            # Reject dangerous image_url schemes
            for bad_url in (
                'javascript:alert(1)',
                'data:text/html,<script>alert(1)</script>',
                'file:///etc/passwd',
                'ftp://example.com/a.png',
            ):
                r_bad = await self.hub.show_media({'image_url': bad_url})
                self.assertFalse(r_bad['ok'], bad_url)
                self.assertEqual(r_bad['error'], 'invalid_image_url')

            # Accept https image & video URLs and QR-only
            r_https = await self.hub.show_media({'image_url': 'https://example.com/pic.jpg'})
            self.assertTrue(r_https['ok'])
            self.assertEqual(r_https['media_type'], 'image')
            r_vid_url = await self.hub.show_media({'media_url': 'https://example.com/promo.mp4'})
            self.assertTrue(r_vid_url['ok'])
            self.assertEqual(r_vid_url['media_type'], 'video')
            self.assertTrue(r_vid_url['has_video'])
            self.assertEqual(ws.sent[-1]['scene']['video_url'], 'https://example.com/promo.mp4')
            r_qr = await self.hub.show_media({'qr_text': 'https://example.com/checkin'})
            self.assertTrue(r_qr['ok'])
            self.assertTrue(r_qr['has_qr'])
            self.assertFalse(r_qr['has_image'])
            self.assertFalse(r_qr['has_video'])

            # Empty media rejected
            self.assertEqual((await self.hub.show_media({}))['error'], 'empty_media')

        _run(scenario())

    def test_media_ring_buffer_eviction(self) -> None:
        ids = [
            self.hub.register_media_bytes(f'img-{i}'.encode(), 'image/png')
            for i in range(remote_screen.MAX_MEDIA_ITEMS + 3)
        ]
        self.assertIsNone(self.hub.get_media(ids[0]))
        self.assertIsNone(self.hub.get_media(ids[2]))
        self.assertIsNotNone(self.hub.get_media(ids[-1]))


class PairCodeAndIsolationTest(unittest.TestCase):
    def test_pair_code_enforced_and_display_token_bypasses_code(self) -> None:
        async def scenario():
            hub = remote_screen.ScreenHub()
            hub._pair_code_override = 'K7M9P2'

            # Bad / empty pair code rejected for PC agent & WS
            r_bad = await hub.register_pc_agent(name='PC', code='WRONG')
            self.assertFalse(r_bad['ok'])
            self.assertEqual(r_bad['error'], 'invalid_pair_code')

            ws_bad = _FakeWebSocket()
            entry_bad, err = await hub.attach_ws(ws_bad, screen_id='W1', code='')
            self.assertIsNone(entry_bad)
            self.assertEqual(err, 'invalid_pair_code')

            # Valid pair code accepted
            ws_ok = _FakeWebSocket()
            entry_ok, err = await hub.attach_ws(ws_ok, screen_id='W1', code='K7M9P2')
            self.assertEqual(err, '')
            disp_tok = entry_ok.display_token

            # Reconnect with display_token succeeds without passing pair_code
            ws_re = _FakeWebSocket()
            entry_re, err2 = await hub.attach_ws(ws_re, screen_id='W1', token=disp_tok, code='')
            self.assertEqual(err2, '')
            self.assertIs(entry_re, entry_ok)

        _run(scenario())

    def test_auto_pair_code_distinct_from_access_token(self) -> None:
        async def scenario():
            hub = remote_screen.ScreenHub()
            saved: list[str] = []

            with (
                mock.patch.object(remote_screen, '_read_pair_code_sync', return_value=('', '')),
                mock.patch.object(remote_screen, '_save_auto_pair_code_sync', side_effect=saved.append),
                mock.patch.object(remote_screen, '_auth_enabled', return_value=True),
                mock.patch.object(remote_screen, '_robot_access_token', return_value='SECRET-ACCESS-TOKEN'),
            ):
                code = await hub.get_effective_pair_code()
                self.assertEqual(len(code), 6)
                self.assertNotEqual(code, 'SECRET-ACCESS-TOKEN')
                self.assertEqual(saved, [code])

                # ACCESS_TOKEN itself must NOT authenticate as pair_code
                self.assertFalse(await hub.verify_pair_code('SECRET-ACCESS-TOKEN'))
                self.assertTrue(await hub.verify_pair_code(code))

        _run(scenario())

    def test_tool_definition_schema_and_sensitive_field(self) -> None:
        defn = remote_screen.tool_definition()
        self.assertEqual(defn['name'], 'remote_screen')
        self.assertEqual(defn['type'], 'actuator')

        input_schema = defn['inputSchema']
        props = input_schema['properties']
        action_prop = props['action']
        actions = action_prop['enum']
        expected_actions = {
            'list_screens', 'connect', 'disconnect',
            'roll_dice', 'rps', 'draw', 'show_text', 'show_media', 'clear',
        }
        self.assertEqual(set(actions), expected_actions)

        # Action dropdown uses plain English enum (no Chinese oneOf labels on action/move/player_move)
        self.assertNotIn('oneOf', action_prop)
        self.assertNotIn('oneOf', props['move'])
        self.assertNotIn('oneOf', props['player_move'])

        # x-action-params declares exact trimmed params per action & readOnly on list_screens
        xap = input_schema.get('x-action-params') or {}
        self.assertEqual(set(xap.keys()), expected_actions)
        self.assertEqual(xap['list_screens']['params'], [])
        self.assertTrue(xap['list_screens'].get('readOnly'))
        self.assertEqual(xap['disconnect']['params'], [])
        self.assertEqual(xap['clear']['params'], [])
        self.assertEqual(xap['connect']['params'], ['screen_id'])
        self.assertEqual(xap['roll_dice']['params'], ['count'])
        self.assertEqual(xap['rps']['params'], ['move', 'player_move'])
        self.assertEqual(xap['draw']['params'], ['min', 'max', 'items', 'count', 'no_repeat'])
        self.assertEqual(xap['show_text']['params'], ['title', 'subtitle', 'countdown_s'])
        self.assertEqual(xap['show_media']['params'], ['media_file', 'media_url', 'qr_text', 'title'])

        # media_file declares format='file' and accept='image/*,video/*' for canvas upload button
        self.assertEqual(props['media_file'].get('format'), 'file')
        self.assertEqual(props['media_file'].get('accept'), 'image/*,video/*')

        # Every param referenced in x-action-params exists in inputSchema.properties,
        # and no extraneous unused properties clutter the card form.
        referenced_params = {p for cfg in xap.values() for p in cfg.get('params', [])}
        self.assertEqual(set(props.keys()), {'action'} | referenced_params)

        pair_cfg = defn['configSchema']['properties']['pair_code']
        self.assertTrue(pair_cfg.get('x-sensitive'))
        self.assertEqual(pair_cfg.get('format'), 'password')
        self.assertEqual(pair_cfg.get('x-options-action'), 'detect')


class DispatchLifecycleTest(_HubTestCase):
    def test_dispatch_start_stop_info_detect_unknown(self) -> None:
        async def scenario():
            await self._connect_web('W-1', '主屏幕')

            info = await self.hub.dispatch('info')
            self.assertEqual(info['state'], 'running')
            self.assertEqual(info['connected_count'], 1)
            self.assertEqual(info['total_count'], 1)

            detect = await self.hub.dispatch('detect')
            self.assertIn('主屏幕', detect['help']['screen_access'])

            stopped = await self.hub.dispatch('stop')
            self.assertEqual(stopped['state'], 'idle')
            self.assertEqual(len(stopped['disconnected']), 1)

            started = await self.hub.dispatch('start')
            self.assertEqual(started['state'], 'running')
            self.assertEqual(started['connected_screens'], 0)

            unknown = await self.hub.dispatch('fly_to_moon')
            self.assertFalse(unknown['ok'])
            self.assertEqual(unknown['error'], 'unknown_action')

        _run(scenario())

    def test_stop_blocks_connect_and_display_until_start(self) -> None:
        async def scenario():
            await self._connect_web('W-STOP', '测试屏')

            stopped = await self.hub.dispatch('stop')
            self.assertEqual(stopped['state'], 'idle')

            # connect and all 6 display actions must fail with screen_stopped
            for action, kwargs in (
                ('connect', {'screen_id': 'W-STOP'}),
                ('roll_dice', {}),
                ('rps', {'move': 'rock'}),
                ('draw', {'min': 1, 'max': 10}),
                ('show_text', {'title': 'blocked'}),
                ('show_media', {'qr_text': 'https://example.com'}),
                ('clear', {}),
            ):
                res = await self.hub.dispatch(action, kwargs)
                self.assertFalse(res['ok'], (action, res))
                self.assertEqual(res['error'], 'screen_stopped', (action, res))

            # Management/read actions continue working while stopped
            self.assertTrue((await self.hub.dispatch('list_screens'))['ok'])
            self.assertTrue((await self.hub.dispatch('disconnect'))['ok'])
            self.assertEqual((await self.hub.dispatch('info'))['state'], 'idle')
            self.assertIn('help', await self.hub.dispatch('detect'))
            self.assertTrue((await self.hub.dispatch('config', {}))['ok'])

            # After start, connect & display work again
            started = await self.hub.dispatch('start')
            self.assertEqual(started['state'], 'running')
            self.assertTrue((await self.hub.connect('W-STOP'))['ok'])
            self.assertTrue((await self.hub.show_text({'title': 'back online'}))['ok'])

        _run(scenario())


# ── FastAPI / auth_middleware / MCP wiring helpers ────────────────────────────

def _load_module_with_stubs(module_name: str, extra_stubs: dict[str, types.ModuleType]):
    """Import `module_name`, injecting `extra_stubs` ONLY when real deps are missing.

    When `extra_stubs` is empty (e.g. inside the real agent-core image), return
    the normal module directly without popping `sys.modules` — removing a
    submodule from `sys.modules` while leaving it attached on its parent package
    desyncs `monkeypatch.setattr('api.mcp_manage....')` from later imports.
    """
    if not extra_stubs:
        return importlib.import_module(module_name)

    before_keys = set(sys.modules.keys())
    added_stubs: list[str] = []
    saved_target = sys.modules.pop(module_name, None)
    parent_pkg, _, child_attr = module_name.rpartition('.')
    saved_parent_attr = None
    has_parent_attr = False
    if parent_pkg and parent_pkg in sys.modules:
        pkg = sys.modules[parent_pkg]
        if hasattr(pkg, child_attr):
            has_parent_attr = True
            saved_parent_attr = getattr(pkg, child_attr)
            delattr(pkg, child_attr)

    try:
        for name, mod in extra_stubs.items():
            if name not in sys.modules:
                sys.modules[name] = mod
                added_stubs.append(name)
        return importlib.import_module(module_name)
    finally:
        to_remove = set(added_stubs) | (set(sys.modules.keys()) - before_keys)
        for name in sorted(to_remove, key=lambda s: s.count('.'), reverse=True):
            sys.modules.pop(name, None)
            p_name, _, c_name = name.rpartition('.')
            if p_name and p_name in sys.modules:
                p_mod = sys.modules[p_name]
                if hasattr(p_mod, c_name):
                    try:
                        delattr(p_mod, c_name)
                    except AttributeError:
                        pass
        if saved_target is not None:
            sys.modules[module_name] = saved_target
        if parent_pkg and parent_pkg in sys.modules:
            pkg = sys.modules[parent_pkg]
            if has_parent_attr:
                setattr(pkg, child_attr, saved_parent_attr)
            elif hasattr(pkg, child_attr):
                delattr(pkg, child_attr)


def _make_fastapi_stubs() -> dict[str, types.ModuleType]:
    """Minimal FastAPI + Pydantic stubs used only when FastAPI is absent on dev host."""
    try:
        import fastapi  # noqa: F401
        import pydantic  # noqa: F401
        return {}
    except ImportError:
        pass

    fa = types.ModuleType('fastapi')
    fa_resp = types.ModuleType('fastapi.responses')
    pyd = types.ModuleType('pydantic')

    class HTTPException(Exception):
        def __init__(self, status_code: int, detail: str = '') -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class WebSocketDisconnect(Exception):
        pass

    class Response:
        def __init__(self, content=b'', media_type: str = '', headers: dict | None = None, status_code: int = 200) -> None:
            self.body = content
            self.media_type = media_type
            self.headers = dict(headers or {})
            self.status_code = status_code

    class JSONResponse(Response):
        def __init__(self, content=None, status_code: int = 200, headers: dict | None = None) -> None:
            super().__init__(content=content, media_type='application/json', headers=headers, status_code=status_code)
            self.content = content

    class FileResponse(Response):
        def __init__(self, path, media_type: str = '', headers: dict | None = None) -> None:
            p = pathlib.Path(path)
            super().__init__(content=p.read_bytes(), media_type=media_type, headers=headers, status_code=200)
            self.path = p

    class APIRouter:
        def __init__(self, prefix: str = '', tags=None) -> None:
            self.prefix = prefix
            self.tags = tags or []
            self.routes: list[tuple[str, str, object]] = []

        def _reg(self, method: str, path: str):
            def deco(fn):
                self.routes.append((method, path, fn))
                return fn
            return deco

        def get(self, path: str, **_kw): return self._reg('GET', path)
        def post(self, path: str, **_kw): return self._reg('POST', path)
        def put(self, path: str, **_kw): return self._reg('PUT', path)
        def delete(self, path: str, **_kw): return self._reg('DELETE', path)
        def websocket(self, path: str, **_kw): return self._reg('WS', path)

    class Request:
        pass

    class WebSocket:
        pass

    class BaseModel:
        def __init__(self, **kwargs) -> None:
            for k, v in self.__class__.__dict__.items():
                if not k.startswith('_') and not callable(v):
                    setattr(self, k, v)
            for k, v in kwargs.items():
                setattr(self, k, v)

    fa.APIRouter = APIRouter
    fa.HTTPException = HTTPException
    fa.WebSocketDisconnect = WebSocketDisconnect
    fa.Request = Request
    fa.WebSocket = WebSocket
    fa.File = lambda *a, **kw: None
    fa.UploadFile = object
    fa.Form = lambda *a, **kw: None
    fa.Query = lambda *a, **kw: None
    fa.Header = lambda *a, **kw: None
    fa.Depends = lambda *a, **kw: None
    fa.responses = fa_resp
    fa_resp.Response = Response
    fa_resp.JSONResponse = JSONResponse
    fa_resp.FileResponse = FileResponse
    fa_resp.StreamingResponse = Response
    pyd.BaseModel = BaseModel
    pyd.Field = lambda default=None, **_kw: default

    return {
        'fastapi': fa,
        'fastapi.responses': fa_resp,
        'pydantic': pyd,
    }


class _FakeRequest:
    def __init__(self, path: str, method: str = 'GET', headers: dict | None = None, query: dict | None = None, host: str = '192.168.1.88') -> None:
        self.url = types.SimpleNamespace(path=path)
        self.method = method
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self.query_params = dict(query or {})
        self.client = types.SimpleNamespace(host=host)


class _FakeServerWebSocket:
    """Simulates a FastAPI WebSocket server connection for `api.remote_screen.screen_ws`."""

    def __init__(self, query_params: dict[str, str], incoming: list[str] | None = None, disconnect_exc=Exception) -> None:
        self.query_params = dict(query_params)
        self._incoming = list(incoming or [])
        self._disconnect_exc = disconnect_exc
        self.accepted = False
        self.closed: tuple[int, str] | None = None
        self.sent: list[dict] = []

    async def accept(self) -> None:
        self.accepted = True

    async def close(self, code: int = 1000, reason: str = '') -> None:
        self.closed = (code, reason)

    async def send_json(self, payload: dict) -> None:
        self.sent.append(payload)

    async def receive_text(self) -> str:
        if self._incoming:
            return self._incoming.pop(0)
        raise self._disconnect_exc()


class AuthMiddlewareAndApiRoutesTest(unittest.TestCase):
    def setUp(self) -> None:
        remote_screen.hub.reset_for_tests()
        self.stubs = _make_fastapi_stubs()

    def tearDown(self) -> None:
        remote_screen.hub.reset_for_tests()

    def test_auth_middleware_exemptions_and_setup_info_protection(self) -> None:
        auth_mod = _load_module_with_stubs('auth', self.stubs)

        async def ok_next(_req):
            return types.SimpleNamespace(status_code=200, content={'ok': True})

        async def scenario():
            with (
                mock.patch.object(auth_mod, '_auth_enabled', True),
                mock.patch.object(auth_mod, '_token', 'ROBOT-MASTER-TOKEN'),
            ):
                # Exempt display-only PC agent, public-meta, & display WS endpoints pass middleware without ACCESS_TOKEN
                for method, path in (
                    ('POST', '/api/screen/agent/register'),
                    ('GET', '/api/screen/agent/poll'),
                    ('POST', '/api/screen/agent/status'),
                    ('POST', '/api/screen/agent/unregister'),
                    ('GET', '/screen/public-meta'),
                    ('GET', '/ws/screen'),
                ):
                    resp = await auth_mod.auth_middleware(_FakeRequest(path, method=method), ok_next)
                    self.assertEqual(resp.status_code, 200, (method, path))

                # /api/screen/setup-info MUST stay protected by ACCESS_TOKEN!
                resp_unauth = await auth_mod.auth_middleware(
                    _FakeRequest('/api/screen/setup-info', method='GET'),
                    ok_next,
                )
                self.assertEqual(resp_unauth.status_code, 401)

                resp_bad = await auth_mod.auth_middleware(
                    _FakeRequest('/api/screen/setup-info', method='GET', headers={'Authorization': 'Bearer WRONG'}),
                    ok_next,
                )
                self.assertEqual(resp_bad.status_code, 401)

                resp_ok = await auth_mod.auth_middleware(
                    _FakeRequest('/api/screen/setup-info', method='GET', headers={'Authorization': 'Bearer ROBOT-MASTER-TOKEN'}),
                    ok_next,
                )
                self.assertEqual(resp_ok.status_code, 200)

        _run(scenario())

    def test_api_routes_and_websocket_lifecycle(self) -> None:
        api_rs = _load_module_with_stubs('api.remote_screen', self.stubs)
        remote_screen.hub._pair_code_override = 'PAIR88'

        async def scenario():
            # 1. Register rejects wrong pair_code with 401
            bad_reg = await api_rs.screen_agent_register(
                api_rs.AgentRegisterRequest(name='PC', code='NOPE'),
            )
            self.assertEqual(bad_reg.status_code, 401)

            # 2. Register succeeds with valid pair_code
            ok_reg = await api_rs.screen_agent_register(
                api_rs.AgentRegisterRequest(name='会议室电脑', screen_id='PC-API1', code='PAIR88', platform='windows', browser='msedge'),
            )
            self.assertIsInstance(ok_reg, dict)
            self.assertTrue(ok_reg['ok'])
            agent_tok = ok_reg['agent_token']

            # 3. Poll / status / unregister reject bad token with 401
            self.assertEqual((await api_rs.screen_agent_poll('PC-API1', 'bad', timeout=0.2)).status_code, 401)
            self.assertEqual(
                (await api_rs.screen_agent_status(api_rs.AgentStatusRequest(screen_id='PC-API1', token='bad', status='closed'))).status_code,
                401,
            )
            self.assertEqual(
                (await api_rs.screen_agent_unregister(api_rs.AgentUnregisterRequest(screen_id='PC-API1', token='bad'))).status_code,
                401,
            )

            # 4. Valid poll & setup-info
            poll_ok = await api_rs.screen_agent_poll('PC-API1', agent_tok, timeout=0.2)
            self.assertTrue(poll_ok['ok'])
            self.assertIsNone(poll_ok['command'])

            info = await api_rs.screen_setup_info()
            self.assertEqual(info['code'], 200)
            self.assertTrue(info['data']['pair_code_required'])
            self.assertEqual(info['data']['pair_code'], 'PAIR88')
            self.assertEqual(len(info['data']['screens']), 1)

            # 5. Media endpoint serves registered bytes & file-backed videos (FileResponse for Range/206)
            media_id = remote_screen.hub.register_media_bytes(b'\x89PNG\r\n\x1a\n123', 'image/png')
            media_resp = await api_rs.screen_media(media_id)
            self.assertEqual(media_resp.body, b'\x89PNG\r\n\x1a\n123')
            self.assertEqual(media_resp.media_type, 'image/png')
            self.assertEqual(media_resp.headers.get('Cache-Control'), 'no-store')
            self.assertEqual(media_resp.headers.get('X-Content-Type-Options'), 'nosniff')
            self.assertIn('sandbox', media_resp.headers.get('Content-Security-Policy', ''))
            self.assertIn("media-src 'self'", media_resp.headers.get('Content-Security-Policy', ''))

            with tempfile.TemporaryDirectory() as tmpdir:
                vid_path = pathlib.Path(tmpdir) / 'clip.mp4'
                vid_path.write_bytes(b'\x00\x00\x00\x18ftypmp42' + b'\x00' * 16)
                vid_id = remote_screen.hub.register_media_file(vid_path, 'video/mp4')
                vid_resp = await api_rs.screen_media(vid_id)
                self.assertEqual(type(vid_resp).__name__, 'FileResponse')
                self.assertEqual(pathlib.Path(vid_resp.path).resolve(), vid_path.resolve())
                self.assertEqual(vid_resp.media_type, 'video/mp4')
                self.assertEqual(vid_resp.headers.get('Cache-Control'), 'no-store')
                self.assertIn("media-src 'self'", vid_resp.headers.get('Content-Security-Policy', ''))

            with self.assertRaises(Exception) as ctx:
                await api_rs.screen_media('missing-id')
            self.assertEqual(getattr(ctx.exception, 'status_code', None), 404)

            # 6. WS rejects bad pair_code with 4401
            ws_bad = _FakeServerWebSocket({'screen_id': 'W-BAD', 'code': 'WRONG'})
            await api_rs.screen_ws(ws_bad)
            self.assertTrue(ws_bad.accepted)
            self.assertEqual(ws_bad.closed, (4401, 'invalid_pair_code'))

            # 7. WS accepts valid pair_code, replies pong to ping, handles rename, detaches in finally
            ws_ok = _FakeServerWebSocket(
                {'screen_id': 'W-OK', 'name': '旧名字', 'code': 'PAIR88'},
                incoming=[
                    'not-json',
                    json.dumps({'type': 'ping'}),
                    json.dumps({'type': 'rename', 'name': '新名字'}),
                ],
            )
            await api_rs.screen_ws(ws_ok)
            self.assertIsNone(ws_ok.closed)
            self.assertEqual(ws_ok.sent[0]['type'], 'hello')
            self.assertEqual(ws_ok.sent[1], {'type': 'pong'})
            self.assertEqual(ws_ok.sent[2]['type'], 'meta')
            self.assertEqual(ws_ok.sent[2]['name'], '新名字')
            # Detached on disconnect
            self.assertNotIn('W-OK', remote_screen.hub._screens)

            # 8. Valid unregister cleans up PC agent
            unreg_ok = await api_rs.screen_agent_unregister(
                api_rs.AgentUnregisterRequest(screen_id='PC-API1', token=agent_tok),
            )
            self.assertTrue(unreg_ok['ok'])
            self.assertNotIn('PC-API1', remote_screen.hub._screens)

        _run(scenario())

    def test_ws_reraises_cancelled_error_after_detach(self) -> None:
        api_rs = _load_module_with_stubs('api.remote_screen', self.stubs)
        remote_screen.hub._pair_code_override = ''

        async def scenario():
            ws_cancel = _FakeServerWebSocket(
                {'screen_id': 'W-CANCEL', 'name': '取消测试'},
                incoming=[],
                disconnect_exc=asyncio.CancelledError,
            )
            with self.assertRaises(asyncio.CancelledError):
                await api_rs.screen_ws(ws_cancel)
            # finally block must have detached the screen cleanly
            self.assertNotIn('W-CANCEL', remote_screen.hub._screens)

        _run(scenario())

    def test_setup_info_and_detect_expose_cert_and_script_hashes(self) -> None:
        api_rs = _load_module_with_stubs('api.remote_screen', self.stubs)
        remote_screen.hub._pair_code_override = 'PIN123'

        def der_tlv(tag: int, body: bytes) -> bytes:
            n = len(body)
            if n < 0x80:
                l_bytes = bytes([n])
            else:
                enc = n.to_bytes((n.bit_length() + 7) // 8, 'big')
                l_bytes = bytes([0x80 | len(enc)]) + enc
            return bytes([tag]) + l_bytes + body

        # Build minimal valid X.509 v3 Certificate DER with known SPKI TLV
        spki_tlv = der_tlv(0x30, b'\x30\x05\x06\x03\x2b\x65\x70\x03\x04\x00\xaa\xbb\xcc')
        tbs_inner = (
            der_tlv(0xA0, der_tlv(0x02, b'\x02'))  # [0] version v3
            + der_tlv(0x02, b'\x01')               # serialNumber
            + der_tlv(0x30, b'')                   # signature alg
            + der_tlv(0x30, b'')                   # issuer
            + der_tlv(0x30, b'')                   # validity
            + der_tlv(0x30, b'')                   # subject
            + spki_tlv                             # subjectPublicKeyInfo
        )
        cert_der = der_tlv(0x30, der_tlv(0x30, tbs_inner) + der_tlv(0x30, b'') + der_tlv(0x03, b'\x00'))
        pem_text = (
            '-----BEGIN CERTIFICATE-----\n'
            + base64.encodebytes(cert_der).decode('ascii')
            + '-----END CERTIFICATE-----\n'
        )
        expected_cert_sha = hashlib.sha256(cert_der).hexdigest().lower()
        expected_spki_b64 = base64.b64encode(hashlib.sha256(spki_tlv).digest()).decode('ascii')
        expected_py_sha = hashlib.sha256(
            (SRC_DIR / 'screen_agents' / 'screen_agent.py').read_bytes()
        ).hexdigest().lower()
        expected_ps1_sha = hashlib.sha256(
            (SRC_DIR / 'screen_agents' / 'screen_agent.ps1').read_bytes()
        ).hexdigest().lower()

        async def scenario():
            with tempfile.TemporaryDirectory() as tmpdir:
                cert_file = pathlib.Path(tmpdir) / 'cert.pem'
                cert_file.write_text(pem_text, encoding='utf-8')
                with mock.patch.object(remote_screen, 'CERT_PEM_PATH', cert_file):
                    info = await api_rs.screen_setup_info()
                    data = info['data']
                    self.assertEqual(data['cert_sha256'], expected_cert_sha)
                    self.assertEqual(data['cert_spki_sha256'], expected_spki_b64)
                    self.assertEqual(data['agent_py_sha256'], expected_py_sha)
                    self.assertEqual(data['agent_ps1_sha256'], expected_ps1_sha)

                    # GET /screen/public-meta exposes ONLY non-secret hashes + pair_code_required
                    # and MUST NEVER leak pair_code or screens!
                    pub_resp = await api_rs.screen_public_meta()
                    self.assertEqual(pub_resp.headers.get('Cache-Control'), 'no-store')
                    pub_body = (
                        json.loads(pub_resp.body.decode('utf-8'))
                        if isinstance(pub_resp.body, (bytes, bytearray))
                        else pub_resp.content
                    )
                    self.assertEqual(
                        set(pub_body.keys()),
                        {'cert_sha256', 'cert_spki_sha256', 'agent_py_sha256', 'agent_ps1_sha256', 'pair_code_required'},
                    )
                    self.assertEqual(pub_body['cert_sha256'], expected_cert_sha)
                    self.assertEqual(pub_body['cert_spki_sha256'], expected_spki_b64)
                    self.assertEqual(pub_body['agent_py_sha256'], expected_py_sha)
                    self.assertEqual(pub_body['agent_ps1_sha256'], expected_ps1_sha)
                    self.assertTrue(pub_body['pair_code_required'])
                    self.assertNotIn('pair_code', pub_body)
                    self.assertNotIn('screens', pub_body)

                    # Agent download routes serve from src/screen_agents/ (outside /work/resource mount)
                    py_resp = await api_rs.screen_agent_py()
                    ps1_resp = await api_rs.screen_agent_ps1()
                    self.assertEqual(pathlib.Path(py_resp.path).resolve(), (SRC_DIR / 'screen_agents' / 'screen_agent.py').resolve())
                    self.assertEqual(pathlib.Path(ps1_resp.path).resolve(), (SRC_DIR / 'screen_agents' / 'screen_agent.ps1').resolve())

                    detect = await remote_screen.hub.detect_for_dialog()
                    self.assertEqual(detect['cert_sha256'], expected_cert_sha)
                    self.assertEqual(detect['cert_spki_sha256'], expected_spki_b64)
                    self.assertIn(expected_cert_sha, detect['help']['pair_code'])

        _run(scenario())

    def test_fastapi_testclient_end_to_end_when_available(self) -> None:
        try:
            import fastapi
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest('fastapi/httpx not installed on local host')

        import auth as auth_mod
        import api.remote_screen as api_rs

        app_api = fastapi.FastAPI()
        app_api.include_router(api_rs.api_router)
        app = fastapi.FastAPI()
        app.middleware('http')(auth_mod.auth_middleware)
        app.mount('/api', app_api)
        app.include_router(api_rs.page_router)

        remote_screen.hub._pair_code_override = 'E2E123'
        with (
            mock.patch.object(auth_mod, '_auth_enabled', True),
            mock.patch.object(auth_mod, '_token', 'MASTER-TOK'),
            TestClient(app) as client,
        ):
            # setup-info requires ACCESS_TOKEN, while /screen/public-meta is accessible without it
            self.assertEqual(client.get('/api/screen/setup-info').status_code, 401)
            r_pub = client.get('/screen/public-meta')
            self.assertEqual(r_pub.status_code, 200)
            pub_json = r_pub.json()
            self.assertTrue(pub_json['pair_code_required'])
            self.assertNotIn('pair_code', pub_json)
            self.assertNotIn('screens', pub_json)
            r_info = client.get('/api/screen/setup-info', headers={'Authorization': 'Bearer MASTER-TOK'})
            self.assertEqual(r_info.status_code, 200)
            self.assertEqual(r_info.json()['data']['pair_code'], 'E2E123')

            # agent register bypasses ACCESS_TOKEN, enforces pair_code
            self.assertEqual(client.post('/api/screen/agent/register', json={'name': 'PC', 'code': 'BAD'}).status_code, 401)
            r_reg = client.post('/api/screen/agent/register', json={'name': 'PC', 'screen_id': 'PC-E2E', 'code': 'E2E123'})
            self.assertEqual(r_reg.status_code, 200)
            tok = r_reg.json()['agent_token']

            # poll rejects bad token, accepts good token
            self.assertEqual(client.get('/api/screen/agent/poll?screen_id=PC-E2E&token=bad&timeout=0.2').status_code, 401)
            r_poll = client.get(f'/api/screen/agent/poll?screen_id=PC-E2E&token={tok}&timeout=0.2')
            self.assertEqual(r_poll.status_code, 200)
            self.assertIsNone(r_poll.json()['command'])

            # WebSocket rejects bad code with 4401 and accepts valid code
            with client.websocket_connect('/ws/screen?screen_id=W-E2E&code=E2E123') as ws:
                hello = ws.receive_json()
                self.assertEqual(hello['type'], 'hello')
                ws.send_text(json.dumps({'type': 'ping'}))
                self.assertEqual(ws.receive_json(), {'type': 'pong'})


class InternalMcpAndStartWiringTest(unittest.TestCase):
    def setUp(self) -> None:
        remote_screen.hub.reset_for_tests()
        remote_screen.hub._pair_code_override = ''

    def tearDown(self) -> None:
        remote_screen.hub.reset_for_tests()

    def _make_mcp_stubs(self) -> dict[str, types.ModuleType]:
        stubs = _make_fastapi_stubs()
        try:
            import aiohttp  # noqa: F401
        except ImportError:
            ah = types.ModuleType('aiohttp')
            ah.ClientSession = object
            ah.ClientTimeout = object
            ah.ClientError = Exception
            stubs['aiohttp'] = ah
        try:
            import jsonschema  # noqa: F401
        except ImportError:
            js = types.ModuleType('jsonschema')
            js.ValidationError = Exception
            js.validate = lambda *_a, **_kw: None
            stubs['jsonschema'] = js
        return stubs

    def test_mcp_client_registers_tool_meta_and_dispatches_remote_screen(self) -> None:
        mcp_client = _load_module_with_stubs('mcp_client', self._make_mcp_stubs())

        fake_mcps = [{
            'id': 'agentcore',
            'name': 'Agent Core',
            'transport': 'internal',
            'tools': [remote_screen.tool_definition()],
        }]

        saved_registry = dict(mcp_client.registry)
        try:
            mcp_client.registry.clear()
            with mock.patch.object(mcp_client.config, 'main', {'services': {'mcp': fake_mcps}}):
                mcp_client._register_internal_mcps()

            self.assertIn('agentcore', mcp_client.registry)
            reg = mcp_client.registry['agentcore']
            self.assertIn('remote_screen', reg['tools'])

            expected_actions = (
                'list_screens', 'connect', 'disconnect',
                'roll_dice', 'rps', 'draw', 'show_text', 'show_media', 'clear',
            )
            expected_split_names = [f'mcp__agentcore__remote_screen__{a}' for a in expected_actions]

            # tool_groups, schemas, split_map, and tool_meta all populated for every split action
            self.assertEqual(set(reg['tool_groups'].get('remote_screen') or []), set(expected_split_names))
            for action, full_name in zip(expected_actions, expected_split_names):
                self.assertIn(full_name, reg['schemas'])
                self.assertEqual(reg['split_map'].get(full_name), {'tool': 'remote_screen', 'action': action})
                meta = reg['tool_meta'].get(full_name)
                self.assertIsNotNone(meta, full_name)
                self.assertEqual(meta['type'], 'actuator')
                if action == 'list_screens':
                    self.assertTrue(meta['read_only'])
                else:
                    self.assertFalse(meta['read_only'])

            # Direct _dispatch_internal still works
            raw = _run(mcp_client._dispatch_internal('agentcore', 'remote_screen', {'action': 'list_screens'}))
            parsed = json.loads(raw)
            self.assertTrue(parsed['ok'])
            self.assertEqual(parsed['total_count'], 0)

            # Split call_tool('mcp__agentcore__remote_screen__roll_dice', {'count': 2}) resolves
            # via split_map -> _dispatch_internal and executes roll_dice on a connected screen!
            async def split_call_scenario():
                ws = _FakeWebSocket()
                entry, err = await remote_screen.hub.attach_ws(ws, screen_id='W-SPLIT', name='拆分屏')
                self.assertEqual(err, '')
                self.assertTrue((await remote_screen.hub.connect(entry.screen_id))['ok'])
                reply = await mcp_client.call_tool('mcp__agentcore__remote_screen__roll_dice', {'count': 2})
                data = json.loads(reply)
                self.assertTrue(data['ok'], data)
                self.assertEqual(data['action'], 'roll_dice')
                self.assertEqual(len(data['values']), 2)
                self.assertEqual(ws.sent[-1]['scene']['kind'], 'dice')

            _run(split_call_scenario())
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(saved_registry)

    def test_api_mcp_manage_dispatches_remote_screen(self) -> None:
        mcp_manage = _load_module_with_stubs('api.mcp_manage', self._make_mcp_stubs())
        req = mcp_manage.MCPCallRequest(tool='remote_screen', arguments={'action': 'info'})
        res = _run(mcp_manage.mcp_call_tool('agentcore', req))
        self.assertEqual(res['code'], 200)
        self.assertEqual(res['data']['state'], 'running')
        self.assertEqual(res['data']['total_count'], 0)

        # Ensure sys.modules and parent `api` package attribute are never desynced
        if 'api' in sys.modules:
            api_pkg = sys.modules['api']
            if 'api.mcp_manage' in sys.modules:
                self.assertIs(getattr(api_pkg, 'mcp_manage', None), sys.modules['api.mcp_manage'])
            else:
                self.assertFalse(hasattr(api_pkg, 'mcp_manage'))

    def test_start_py_and_mcp_manage_static_wiring(self) -> None:
        start_src = (SRC_DIR / 'start.py').read_text(encoding='utf-8')
        self.assertIn('remote_screen.tool_definition()', start_src)
        self.assertIn('app_api.include_router(api.remote_screen.api_router)', start_src)
        self.assertIn('app.include_router(api.remote_screen.page_router)', start_src)
        self.assertIn('await remote_screen.hub.disconnect()', start_src)
        self.assertIn("'GET /api/screen/agent/poll'", start_src)
        # page_router MUST be mounted before the catch-all '/' StaticFiles mount
        idx_page = start_src.index('app.include_router(api.remote_screen.page_router)')
        idx_static = start_src.index("app.mount('/',")
        self.assertLess(idx_page, idx_static)

        mcp_manage_src = (SRC_DIR / 'api' / 'mcp_manage.py').read_text(encoding='utf-8')
        self.assertIn("if req.tool == 'remote_screen':", mcp_manage_src)
        self.assertIn('await remote_screen.hub.dispatch(', mcp_manage_src)


class PcAgentScriptsContractTest(unittest.TestCase):
    def test_screen_agent_py_syntax_help_and_stdlib_only(self) -> None:
        import ast
        import py_compile
        import subprocess

        py_path = SRC_DIR / 'screen_agents' / 'screen_agent.py'
        self.assertTrue(py_path.is_file())
        self.assertFalse((AGENT_CORE_DIR / 'resource' / 'screen').exists(), 'Agents must live in src/screen_agents/, not shadowed resource/')
        py_compile.compile(str(py_path), doraise=True)

        # Ensure stdlib-only imports (no third-party dependencies)
        tree = ast.parse(py_path.read_text(encoding='utf-8'))
        stdlib = sys.stdlib_module_names
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split('.')[0]
                    self.assertIn(top, stdlib, f'Non-stdlib import: {top}')
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split('.')[0]
                self.assertIn(top, stdlib, f'Non-stdlib import: {top}')

        proc = subprocess.run(
            [sys.executable, str(py_path), '--help'],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ('--server', '--name', '--code', '--screen-id', '--browser', '--cert-sha256', '--spki-sha256', '--insecure'):
            self.assertIn(flag, proc.stdout)
        self.assertNotIn('--verify-tls', proc.stdout)

        src = py_path.read_text(encoding='utf-8')
        for ep in ('/api/screen/agent/register', '/api/screen/agent/poll', '/api/screen/agent/status', '/api/screen/agent/unregister'):
            self.assertIn(ep, src)

    def test_screen_agent_py_tls_pinning_and_browser_flags(self) -> None:
        import http.client
        import importlib.util
        import ssl

        py_path = SRC_DIR / 'screen_agents' / 'screen_agent.py'
        spec = importlib.util.spec_from_file_location('_test_screen_agent_mod', py_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Fingerprint normalization & validation
        sample_der = b'test-der-certificate-bytes'
        sample_hex = hashlib.sha256(sample_der).hexdigest()
        colon_upper = ':'.join(sample_hex[i:i + 2].upper() for i in range(0, 64, 2))
        self.assertEqual(mod.normalize_cert_sha256(colon_upper), sample_hex)
        with self.assertRaises(ValueError):
            mod.normalize_cert_sha256('not-a-valid-sha256')

        sample_spki = base64.b64encode(hashlib.sha256(b'spki-key').digest()).decode('ascii')
        self.assertEqual(mod.normalize_spki_sha256(sample_spki), sample_spki)
        with self.assertRaises(ValueError):
            mod.normalize_spki_sha256('short')

        # Strict TLS default opener enforces CERT_REQUIRED
        strict_opener = mod.build_https_opener()
        https_handlers = [h for h in strict_opener.handlers if isinstance(h, mod.urllib.request.HTTPSHandler)]
        self.assertEqual(len(https_handlers), 1)
        self.assertEqual(https_handlers[0]._context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(https_handlers[0]._context.check_hostname)

        # PinnedHTTPSConnection accepts matching cert and fails closed on mismatch
        class _FakeSock:
            def __init__(self, der: bytes) -> None:
                self._der = der
                self.closed = False

            def getpeercert(self, binary_form: bool = False):
                return self._der if binary_form else {}

            def close(self) -> None:
                self.closed = True

        conn_ok = mod.PinnedHTTPSConnection('127.0.0.1', 15678, pinned_sha256=sample_hex)
        fake_sock_ok = _FakeSock(sample_der)
        with mock.patch.object(http.client.HTTPSConnection, 'connect', side_effect=lambda: setattr(conn_ok, 'sock', fake_sock_ok)):
            conn_ok.connect()
        self.assertFalse(fake_sock_ok.closed)

        conn_bad = mod.PinnedHTTPSConnection('127.0.0.1', 15678, pinned_sha256=sample_hex)
        fake_sock_bad = _FakeSock(b'attacker-mitm-cert')
        with mock.patch.object(http.client.HTTPSConnection, 'connect', side_effect=lambda: setattr(conn_bad, 'sock', fake_sock_bad)):
            with self.assertRaises(ssl.SSLCertVerificationError):
                conn_bad.connect()
        self.assertTrue(fake_sock_bad.closed)

        # Browser launch flags matrix on HTTPS
        strict_args = mod.IsolatedBrowser().build_launch_args('/bin/chrome', '/tmp/p', 'https://192.168.1.5:15678', '/screen')
        self.assertNotIn('--ignore-certificate-errors', strict_args)
        self.assertFalse(any(a.startswith('--ignore-certificate-errors-spki-list=') for a in strict_args))

        spki_args = mod.IsolatedBrowser(spki_sha256=sample_spki).build_launch_args('/bin/chrome', '/tmp/p', 'https://192.168.1.5:15678', '/screen')
        self.assertNotIn('--ignore-certificate-errors', spki_args)
        self.assertIn(f'--ignore-certificate-errors-spki-list={sample_spki}', spki_args)

        insecure_args = mod.IsolatedBrowser(insecure=True).build_launch_args('/bin/chrome', '/tmp/p', 'https://192.168.1.5:15678', '/screen')
        self.assertIn('--ignore-certificate-errors', insecure_args)

    def test_screen_agent_ps1_contract_and_ast_when_powershell_available(self) -> None:
        import shutil
        import subprocess

        ps1_path = SRC_DIR / 'screen_agents' / 'screen_agent.ps1'
        self.assertTrue(ps1_path.is_file())
        raw = ps1_path.read_bytes()
        # UTF-8 BOM ensures Windows PowerShell 5.1 reads Chinese strings cleanly
        self.assertTrue(raw.startswith(b'\xef\xbb\xbf'), 'screen_agent.ps1 should carry UTF-8 BOM for PS 5.1')
        src = raw.decode('utf-8-sig')
        for ep in ('/api/screen/agent/register', '/api/screen/agent/poll', '/api/screen/agent/status', '/api/screen/agent/unregister'):
            self.assertIn(ep, src)
        for param in ('$Server', '$Name', '$Code', '$ScreenId', '$Browser', '$CertSha256', '$SpkiSha256', '$Insecure'):
            self.assertIn(param, src)
        self.assertNotIn('$VerifyTls', src)
        self.assertIn('--ignore-certificate-errors-spki-list=', src)

        pwsh = shutil.which('powershell') or shutil.which('pwsh')
        if pwsh:
            cmd = (
                "$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile("
                f"'{str(ps1_path)}', [ref]$null, [ref]$e); "
                "if ($e -and $e.Count -gt 0) { $e | ForEach-Object { Write-Error $_.Message }; exit 1 }"
            )
            proc = subprocess.run([pwsh, '-NoProfile', '-Command', cmd], capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)


class FrontendContractAndSecurityTest(unittest.TestCase):
    def test_frontend_assets_exist_no_innerhtml_no_cdn(self) -> None:
        import re

        web_dir = AGENT_CORE_DIR / 'web'
        files = [
            web_dir / 'screen.html',
            web_dir / 'screen-setup.html',
            web_dir / 'css' / 'screen.css',
            web_dir / 'js' / 'remote-screen.js',
        ]
        for p in files:
            self.assertTrue(p.is_file(), f'Missing frontend asset: {p}')
            self.assertLess(p.stat().st_size, 500 * 1024, f'File exceeds 500KB: {p}')

        for p in (web_dir / 'screen.html', web_dir / 'screen-setup.html', web_dir / 'js' / 'remote-screen.js'):
            src = p.read_text(encoding='utf-8')
            # Must never assign scene or screen text via innerHTML / outerHTML / insertAdjacentHTML
            self.assertIsNone(re.search(r'\.\s*(innerHTML|outerHTML)\s*[+=]', src), f'Unsafe HTML assignment in {p.name}')
            self.assertNotIn('insertAdjacentHTML', src, f'insertAdjacentHTML in {p.name}')
            self.assertNotIn('document.write', src, f'document.write in {p.name}')

        for p in files:
            src = p.read_text(encoding='utf-8')
            for cdn in ('cdnjs.', 'unpkg.com', 'jsdelivr.net', 'fonts.googleapis.com', 'cdn.tailwindcss.com'):
                self.assertNotIn(cdn, src, f'External CDN reference {cdn} in {p.name}')

    def test_remote_screen_js_and_setup_syntax_with_node(self) -> None:
        import re
        import shutil
        import subprocess

        node = shutil.which('node')
        if not node:
            self.skipTest('node not installed on this host')

        js_path = AGENT_CORE_DIR / 'web' / 'js' / 'remote-screen.js'
        proc = subprocess.run([node, '--check', str(js_path)], capture_output=True, text=True, timeout=15, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)

        # Also syntax-check the inline <script type="module"> in screen-setup.html
        setup_html = (AGENT_CORE_DIR / 'web' / 'screen-setup.html').read_text(encoding='utf-8')
        m = re.search(r'<script[^>]*type="module"[^>]*>(.*?)</script>', setup_html, re.DOTALL)
        self.assertIsNotNone(m, 'Missing inline module script in screen-setup.html')
        with tempfile.NamedTemporaryFile('w', suffix='.mjs', encoding='utf-8', delete=False) as tf:
            tf.write(m.group(1))
            tmp_mjs = tf.name
        try:
            proc2 = subprocess.run([node, '--check', tmp_mjs], capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
        finally:
            try:
                os.unlink(tmp_mjs)
            except OSError:
                pass

    def test_frontend_matches_backend_ws_and_http_contract(self) -> None:
        js_src = (AGENT_CORE_DIR / 'web' / 'js' / 'remote-screen.js').read_text(encoding='utf-8')
        setup_src = (AGENT_CORE_DIR / 'web' / 'screen-setup.html').read_text(encoding='utf-8')

        # WS endpoint, auth close code, message types, and scene fields
        for token in (
            '/ws/screen',
            '4401',
            "case 'hello'",
            "case 'meta'",
            "case 'connected'",
            "case 'disconnected'",
            "case 'scene'",
            "case 'pong'",
            "type: 'ping'",
            "type: 'rename'",
            "case 'dice'",
            "case 'rps'",
            "case 'draw'",
            "case 'text'",
            "case 'media'",
            "case 'ready'",
            'display_token',
            'qr_payload',
            'autoclose',
            'duration_ms',
            'move_zh',
            'player_move',
            'player_move_zh',
            'outcome',
            'countdown_ms',
            'reel_samples',
            'countdown_end_ms',
            'image_url',
            'video_url',
            'media_type',
            'media_url',
            "el('video', 'media-video')",
            'video.pause()',
            "video.removeAttribute('src')",
            'video.muted = true',
            'qr_text',
            '/screen/media/',
        ):
            self.assertIn(token, js_src, f'Expected contract token {token!r} in remote-screen.js')

        # Setup page HTTP endpoints, TLS pinning fields & graceful 401 handling
        for token in (
            '/screen/public-meta',
            '/api/screen/setup-info',
            '401',
            'pair_code_required',
            'pair_code',
            'cert_sha256',
            'cert_spki_sha256',
            'agent_py_sha256',
            'agent_ps1_sha256',
            '-EncodedCommand',
            'ConvertFrom-Json',
            '--cert-sha256',
            '--spki-sha256',
            '-CertSha256',
            '-SpkiSha256',
            '/screen/agent.ps1',
            '/screen/agent.py',
            '/screen',
        ):
            self.assertIn(token, setup_src, f'Expected contract token {token!r} in screen-setup.html')
        self.assertIn('dom.inputInsecure.checked = false', setup_src)
        # Advanced options & CLI must stay collapsed in a closed <details> by default
        self.assertIn('<details id="advanced-details" class="advanced">', setup_src)
        self.assertNotIn('<details id="advanced-details" class="advanced" open', setup_src)
        self.assertIn('<div id="pair-code-field" class="field hidden">', setup_src)
        self.assertIn('最小化', setup_src)
        self.assertIn('MINIMIZE', setup_src)

    def test_setup_launcher_bat_injection_and_tls_defaults_with_node(self) -> None:
        import re
        import shutil
        import subprocess

        node = shutil.which('node')
        if not node:
            self.skipTest('node not installed on this host')

        setup_html = (AGENT_CORE_DIR / 'web' / 'screen-setup.html').read_text(encoding='utf-8')
        m = re.search(r'<script[^>]*type="module"[^>]*>(.*?)</script>', setup_html, re.DOTALL)
        self.assertIsNotNone(m)

        # Extract pure helper/builder functions up to `function renderIntegrityPills`
        script_body = m.group(1)
        cut_idx = script_body.index('function renderIntegrityPills')
        # Keep only functions from `function stripControlChars` onwards so no DOM globals execute
        start_idx = script_body.index('function stripControlChars')
        pure_fns = script_body[start_idx:cut_idx]

        harness = (
            "const window = { location: { origin: 'https://192.168.1.50:15678' } };\n"
            + pure_fns
            + r"""
const malicious = {
  server: 'https://192.168.1.50:15678',
  name: '" & calc & " %COMSPEC% | ^! $(whoami)',
  code: '" | echo pwned & "',
  certSha256: '',
  spkiSha256: '',
  agentPySha256: '',
  agentPs1Sha256: '',
  insecure: false,
  isHttps: true,
};
const pinned = {
  ...malicious,
  certSha256: 'a'.repeat(64),
  spkiSha256: 'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=',
  agentPySha256: 'b'.repeat(64),
  agentPs1Sha256: 'c'.repeat(64),
};
const insecureCfg = { ...malicious, insecure: true };

const out = {
  batDefault: buildBatContent(malicious),
  batPinned: buildBatContent(pinned),
  batInsecure: buildBatContent(insecureCfg),
  psDefault: buildPowerShellCommand(malicious),
  psPinned: buildPowerShellCommand(pinned),
  psInsecure: buildPowerShellCommand(insecureCfg),
  unixDefault: buildUnixCommand(malicious),
  unixPinned: buildUnixCommand(pinned),
  unixInsecure: buildUnixCommand(insecureCfg),
  shDefault: buildShContent(malicious),
  shPinned: buildShContent(pinned),
  shInsecure: buildShContent(insecureCfg),
  badUrl: sanitizeServerUrl('javascript:alert(1)', 'https://robot:15678'),
};
console.log(JSON.stringify(out));
"""
        )
        proc = subprocess.run(
            [node, '--input-type=module', '-e', harness],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        res = json.loads(proc.stdout)

        # 1. Verify .bat uses pure Base64 -EncodedCommand with zero cmd metacharacter injection & <8191 cmd limit
        for key in ('batDefault', 'batPinned'):
            bat = res[key]
            m_enc = re.search(r'powershell\.exe -NoProfile -ExecutionPolicy Bypass -EncodedCommand ([A-Za-z0-9+/=]+)', bat)
            self.assertIsNotNone(m_enc, bat)
            self.assertLess(max(len(line) for line in bat.splitlines()), 8191, f'{key} exceeds cmd.exe 8191 line limit')
            for forbidden in ('calc', 'pwned', 'COMSPEC', 'whoami', '&', '|', '"', '%', '!', '^'):
                self.assertNotIn(forbidden, bat, f'Forbidden token {forbidden!r} leaked into {key}')

            # Decode UTF-16LE PowerShell bootstrap & verify inner UTF-8 Base64 JSON roundtrip
            ps_script = base64.b64decode(m_enc.group(1)).decode('utf-16-le')
            m_json = re.search(r"FromBase64String\('([A-Za-z0-9+/=]+)'\)", ps_script)
            self.assertIsNotNone(m_json, ps_script)
            cfg_obj = json.loads(base64.b64decode(m_json.group(1)).decode('utf-8'))
            self.assertEqual(cfg_obj['name'], '" & calc & " %COMSPEC% | ^! $(whoami)')
            self.assertEqual(cfg_obj['code'], '" | echo pwned & "')
            self.assertFalse(cfg_obj['insecure'])

            if key == 'batDefault':
                self.assertNotIn('SkipCertificateCheck', ps_script)
                self.assertNotIn('MSkip', ps_script)
            else:
                self.assertIn('MPin5', ps_script)
                self.assertIn('Get-FileHash', ps_script)
                self.assertNotIn('MSkip', ps_script)

        # 2. Default HTTPS commands/launchers never disable TLS verification
        for key in ('psDefault', 'unixDefault', 'shDefault'):
            text = res[key]
            self.assertNotIn('SkipCertificateCheck', text, key)
            self.assertNotIn('-fsSLk', text, key)
            self.assertNotIn('--insecure', text, key)
            self.assertNotIn('-Insecure', text, key)

        # 3. Pinned HTTPS uses cert pinning + script SHA-256 verification without bypass
        self.assertIn('-CertSha256', res['psPinned'])
        self.assertIn('-SpkiSha256', res['psPinned'])
        self.assertIn('Get-FileHash', res['psPinned'])
        self.assertNotIn('-Insecure', res['psPinned'])
        self.assertIn('getpeercert(binary_form=True)', res['unixPinned'])
        self.assertIn('--cert-sha256', res['unixPinned'])
        self.assertIn('--spki-sha256', res['unixPinned'])
        self.assertNotIn('-fsSLk', res['unixPinned'])
        self.assertNotIn('--insecure', res['unixPinned'])
        self.assertIn('getpeercert(binary_form=True)', res['shPinned'])
        self.assertNotIn('--insecure', res['shPinned'])

        # 4. Explicit insecure opt-in adds bypass flags
        self.assertIn('-Insecure', res['psInsecure'])
        self.assertIn('--insecure', res['unixInsecure'])
        self.assertIn('-fsSLk', res['shInsecure'])

        # 5. Dangerous server URL schemes are rejected
        self.assertFalse(res['badUrl']['valid'])
        self.assertEqual(res['badUrl']['url'], 'https://robot:15678')


if __name__ == '__main__':
    unittest.main()
