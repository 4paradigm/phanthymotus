"""The model request keeps tool images and the next user turn in order."""

import copy

import pytest

from client.llm import _prepare_messages


IMAGE_A = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}
IMAGE_B = {'type': 'image_url', 'image_url': 'data:image/jpeg;base64,BBBB'}


@pytest.mark.parametrize('user_content', [
    'describe this',
    [{'type': 'text', 'text': 'describe this'}, IMAGE_B],
    None,
])
def test_tool_images_are_combined_with_next_user_message(user_content):
    original = [
        {'role': 'tool', 'tool_call_id': 'call-a', 'content': [IMAGE_A]},
        {'role': 'user', 'name': 'person', 'content': user_content},
    ]
    snapshot = copy.deepcopy(original)

    result = _prepare_messages(original)

    assert [message['role'] for message in result] == ['tool', 'user']
    assert result[0]['tool_call_id'] == 'call-a'
    assert result[1]['name'] == 'person'
    assert result[1]['content'][0]['text'] == '[Image output from tool call call-a]'
    assert result[1]['content'][1] == IMAGE_A
    if user_content is not None:
        assert result[1]['content'][2] == {'type': 'text', 'text': 'describe this'}
    if isinstance(user_content, list):
        assert result[1]['content'][3]['image_url'] == {'url': IMAGE_B['image_url']}
    assert original == snapshot


@pytest.mark.parametrize('next_message', [None, {'role': 'assistant', 'content': 'done'}])
def test_tool_batch_keeps_results_together_and_preserves_image_order(next_message):
    messages = [
        {'role': 'tool', 'tool_call_id': 'a', 'content': [IMAGE_A]},
        {'role': 'tool', 'tool_call_id': 'b', 'content': [
            {'type': 'text', 'text': 'camera'}, IMAGE_B,
        ]},
    ]
    if next_message:
        messages.append(next_message)

    result = _prepare_messages(messages)

    assert [message['role'] for message in result[:3]] == ['tool', 'tool', 'user']
    assert result[1]['content'] == [{'type': 'text', 'text': 'camera'}]
    image_message = result[2]['content']
    assert image_message[0]['text'].endswith('call a]')
    assert image_message[1] == IMAGE_A
    assert image_message[2]['text'].endswith('call b]')
    assert image_message[3]['image_url'] == {'url': IMAGE_B['image_url']}
    if next_message:
        assert result[3] == next_message


def test_messages_without_tool_images_are_not_rewritten():
    messages = [{'role': 'user', 'content': 'hello'},
                {'role': 'tool', 'tool_call_id': 'a', 'content': 'ok'}]
    assert _prepare_messages(messages) == messages
