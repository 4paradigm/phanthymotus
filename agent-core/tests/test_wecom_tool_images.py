"""Tool-image normalization preserves complete batches and the following turn."""
import copy
import pytest
from client.llm import _prepare_messages

A = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}
B = {'type': 'image_url', 'image_url': 'data:image/jpeg;base64,BBBB'}
C = {'type': 'image_url', 'image_url': {'url': B['image_url']}}
TEXT = {'type': 'text', 'text': 'describe this'}
IMAGES = [{'type': 'text', 'text': '[Image output from tool call a]'}, A,
          {'type': 'text', 'text': '[Image output from tool call b]'}, C]


@pytest.mark.parametrize('following,expected', [
    ([], [{'role': 'user', 'content': IMAGES}]),
    ([{'role': 'assistant', 'content': 'done'}],
     [{'role': 'user', 'content': IMAGES}, {'role': 'assistant', 'content': 'done'}]),
    *[([{'role': 'user', 'name': 'person', 'content': before}],
       [{'role': 'user', 'name': 'person', 'content': IMAGES + after}])
      for before, after in [('describe this', [TEXT]), ([TEXT, B], [TEXT, C]), (None, [])]],
])
def test_images_follow_complete_tool_batch(following, expected):
    messages = [{'role': 'tool', 'tool_call_id': 'a', 'content': [A]},
                {'role': 'tool', 'tool_call_id': 'b', 'content': [{'type': 'text', 'text': 'camera'}, B]}]
    snapshot = copy.deepcopy(messages + following)
    assert _prepare_messages(messages + following) == [
        dict(messages[0], content='[Image output attached below.]'),
        dict(messages[1], content=[{'type': 'text', 'text': 'camera'}]), *expected]
    assert messages + following == snapshot


def test_plain_messages_are_unchanged():
    messages = [{'role': 'user', 'content': 'hello'}, {'role': 'tool', 'tool_call_id': 'a', 'content': 'ok'}]
    assert _prepare_messages(messages) == messages
