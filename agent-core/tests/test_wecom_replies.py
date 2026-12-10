"""Outbound text respects WeCom's UTF-8 limit and preserves partial delivery."""

import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from channel.adapter import Attachment, OutboundMessage, PartialSendError
from channel.adapters import wecom


TEXT_LIMIT = 20480
PNG = b'\x89PNG\r\n\x1a\nimage bytes'


class ReplyClient:
    is_connected = True

    def __init__(self, fail_at=None, error=None):
        self.replies = []
        self.fail_at = fail_at
        self.error = error

    async def reply_stream(self, frame, *, stream_id, content, finish):
        assert len(content.encode('utf-8')) <= TEXT_LIMIT
        self.replies.append((frame, stream_id, content, finish))
        if len(self.replies) == self.fail_at:
            raise self.error
        return {'errcode': 0, 'headers': frame['headers']}

    async def reply(self, frame, body, cmd=None):
        return {'errcode': 0, 'headers': frame['headers']}

    def disconnect(self):
        self.is_connected = False


def ready_adapter(client):
    channel = wecom.WecomAdapter('wecom-test', 'wecom', {}, AsyncMock())
    channel._client = client
    channel._running = channel._authenticated = True
    channel._msgid_to_req['message-1'] = wecom._ReplyContext('req-1', time.time())
    return channel


def message(**kwargs):
    return OutboundMessage(chat_id='chat', reply_to_message_id='message-1', **kwargs)


@pytest.mark.parametrize('text', [
    'a' * TEXT_LIMIT,
    'a' * (TEXT_LIMIT + 1),
    '汉' * 7000,
    'a' * (TEXT_LIMIT - 1) + '😀汉尾',
    '汉' * 6826 + 'ab',
    '😀' * 10241,
], ids=['exact-ascii', 'long-ascii', 'long-chinese', 'unicode-boundary',
        'exact-mixed', 'three-parts'])
def test_text_is_split_without_losing_unicode_or_reply_context(text):
    async def run():
        client = ReplyClient()
        channel = ready_adapter(client)
        await channel.send_message(message(text=text))
        assert ''.join(reply[2] for reply in client.replies) == text
        assert all(reply[0]['headers']['req_id'] == 'req-1' for reply in client.replies)
        assert all(reply[2] and reply[3] is True for reply in client.replies)
        assert len({reply[1] for reply in client.replies}) == len(client.replies)
        if len(text.encode('utf-8')) <= TEXT_LIMIT:
            assert len(client.replies) == 1
        else:
            assert len(client.replies) > 1

    asyncio.run(run())


def test_attachment_captions_share_the_text_limit(tmp_path):
    path = tmp_path / 'image.png'
    path.write_bytes(PNG)
    caption = '汉' * 7000

    async def run():
        client = ReplyClient()
        channel = ready_adapter(client)
        channel._upload_reply_image = AsyncMock(return_value='media-1')
        await channel.send_message(message(
            text='说明', files=[Attachment(kind='image', path=str(path), caption=caption)]))
        assert ''.join(reply[2] for reply in client.replies) == '说明\n' + caption
        channel._upload_reply_image.assert_awaited_once_with(PNG, '.png')

    asyncio.run(run())


def test_first_part_rejection_is_not_reported_as_partial_delivery():
    async def run():
        client = ReplyClient(fail_at=1, error=RuntimeError(
            'Reply ack error: errcode=40058, errmsg=rejected'))
        channel = ready_adapter(client)
        with pytest.raises(wecom.WecomError, match='errcode=40058'):
            await channel.send_message(message(text='a' * (TEXT_LIMIT + 1)))
        assert len(client.replies) == 1

    asyncio.run(run())


@pytest.mark.parametrize('timeout', [False, True], ids=['rejected', 'ack-timeout'])
def test_later_part_failure_reports_sent_parts_and_unsent_images(timeout):
    async def run():
        error = TimeoutError() if timeout else RuntimeError(
            'Reply ack error: errcode=40058, errmsg=rejected')
        client = ReplyClient(fail_at=2, error=error)
        channel = ready_adapter(client)
        channel._upload_reply_image = AsyncMock()
        with pytest.raises(PartialSendError) as failure:
            await channel.send_message(message(text='a' * (TEXT_LIMIT * 2 + 1), image_bytes=PNG))
        assert failure.value.sent == ['text part 1/3']
        details = '\n'.join(failure.value.failures)
        assert 'text part 2/3' in details
        assert 'text part 3/3' in details and 'not sent' in details
        assert 'image 1' in details and 'not sent' in details
        assert len(client.replies) == 2
        channel._upload_reply_image.assert_not_awaited()
        if timeout:
            assert 'delivery is unknown' in details
            assert channel.status() == 'disconnected'

    asyncio.run(run())


def test_image_failure_retains_all_successful_text_parts():
    async def run():
        channel = ready_adapter(ReplyClient())
        channel._upload_reply_image = AsyncMock(side_effect=wecom.WecomError('upload failed'))
        with pytest.raises(PartialSendError) as failure:
            await channel.send_message(message(text='a' * (TEXT_LIMIT + 1), image_bytes=PNG))
        assert failure.value.sent == ['text part 1/2', 'text part 2/2']
        assert failure.value.failures == ['image 1: upload failed']

    asyncio.run(run())
