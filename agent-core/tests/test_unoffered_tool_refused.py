"""The main loop only executes MCP tools it actually offered the model this turn.

Orin 6, 12-12: the simulator's container had been removed, but the model kept
calling `mcp__mcp-1789829048__tts__speak` because hundreds of such calls sat in
the conversation history. The tool list sent to the model already left the
offline device out (`_get_bound_tool_schemas` checks `online`), yet the call was
dispatched anyway and came back as a connection error. The same hole let a model
reach a tool that is registered but not wired to decision_core on the canvas —
an actuator included.
"""
import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))

import mcp_client  # noqa: E402

OFFERED = {
    'mcp__perc__tts',                    # unsplit tool, action passed as an argument
    'mcp__perc__asr',
    'mcp__r1__loco__move',               # split tool
    'mcp__r1__loco__stop',
    'mcp__r1__head__move',               # another split tool with a `move` action
    'mcp__arm__gripper__open',
}


class OfferedNameTest(unittest.TestCase):
    def test_exact_name(self):
        self.assertTrue(mcp_client.offered_name('mcp__perc__tts', OFFERED))
        self.assertTrue(mcp_client.offered_name('mcp__r1__loco__stop', OFFERED))

    def test_device_not_offered(self):
        # the Orin 6 case: a removed simulator's tool named from history
        self.assertFalse(mcp_client.offered_name('mcp__mcp-1789829048__tts__speak', OFFERED))

    def test_tool_of_an_offered_device_that_is_not_wired(self):
        self.assertFalse(mcp_client.offered_name('mcp__r1__arm__move', OFFERED))
        self.assertFalse(mcp_client.offered_name('mcp__perc__vop', OFFERED))

    def test_action_spelled_onto_an_unsplit_tool(self):
        # call_tool resolves this to tts(action=speak); it is the offered tts tool
        self.assertTrue(mcp_client.offered_name('mcp__perc__tts__speak', OFFERED))

    def test_dropped_tool_segment_unambiguous(self):
        self.assertTrue(mcp_client.offered_name('mcp__r1__stop', OFFERED))
        self.assertTrue(mcp_client.offered_name('mcp__arm__open', OFFERED))

    def test_dropped_tool_segment_ambiguous_is_not_offered(self):
        # loco__move and head__move both end in `move`; call_tool refuses it too
        self.assertFalse(mcp_client.offered_name('mcp__r1__move', OFFERED))

    def test_not_an_mcp_name(self):
        self.assertFalse(mcp_client.offered_name('finish', OFFERED))
        self.assertFalse(mcp_client.offered_name('mcp__only', OFFERED))

    def test_empty_offer_refuses_everything(self):
        self.assertFalse(mcp_client.offered_name('mcp__perc__tts', set()))


class DispatchGuardOrderTest(unittest.TestCase):
    """`_dispatch` is a closure inside `_one_turn`, which needs the prompt builder,
    the client, the registry and the DB to run — so, as the neighbouring tests do,
    pin the order in the source: the refusal must come before anything that can
    reach a device (the ACP barrier and call_tool)."""

    def test_refusal_precedes_barrier_and_dispatch(self):
        src = (pathlib.Path(__file__).resolve().parents[1] / 'src' / 'event' / 'llm.py').read_text(
            encoding='utf-8')
        body = src[src.index('async def _dispatch(call: dict) -> dict:'):]
        guard = body.index('mcp_client.offered_name(name, bound_tool_names)')
        barrier = body.index('_acp_barrier(name')
        call = re.search(r'mcp_client\.call_tool\(', body).start()
        self.assertLess(guard, barrier)
        self.assertLess(guard, call)
        # and it returns instead of falling through
        self.assertIn("return {'id': call['id'], 'result':", body[guard:barrier])


if __name__ == '__main__':
    unittest.main()
