"""Shared Feishu/WeCom duplicate-window and logging contracts."""

from unittest.mock import AsyncMock

import pytest

from channel.adapters.feishu import FeishuAdapter
from channel.adapters.wecom import WecomAdapter


@pytest.fixture(params=[('feishu', FeishuAdapter), ('wecom', WecomAdapter)],
                ids=['feishu', 'wecom'])
def make_adapter(request):
    platform, adapter_cls = request.param
    return lambda channel_id='test': adapter_cls(channel_id, platform, {}, AsyncMock())


def test_empty_ids_are_not_deduplicated(make_adapter):
    adapter = make_adapter()
    assert adapter._is_duplicate('') is False
    assert adapter._is_duplicate('') is False
    assert adapter._is_duplicate('first') is False
    assert adapter._is_duplicate('first') is True
    assert adapter._is_duplicate('second') is False


def test_window_keeps_512_distinct_ids_without_refreshing_duplicate_hits(make_adapter):
    adapter = make_adapter()
    for index in range(512):
        assert adapter._is_duplicate(f'message-{index}') is False
    assert adapter._is_duplicate('message-0') is True
    assert adapter._is_duplicate('message-512') is False
    assert adapter._is_duplicate('message-1') is True
    assert adapter._is_duplicate('message-0') is False
    assert adapter._is_duplicate('message-1') is False


def test_duplicate_windows_are_per_adapter_instance(make_adapter):
    first, second = make_adapter('first'), make_adapter('second')
    assert first._is_duplicate('same-id') is False
    assert second._is_duplicate('same-id') is False
    assert first._is_duplicate('same-id') is True
    assert second._is_duplicate('same-id') is True


def test_duplicate_logs_are_sampled_escaped_and_capped(make_adapter, capsys):
    adapter = make_adapter()
    message_id = '\x00\n' + 'x' * 200
    assert adapter._is_duplicate(message_id) is False
    for _ in range(200):
        assert adapter._is_duplicate(message_id) is True
    assert capsys.readouterr().out.splitlines() == [
        f'[{adapter.platform}] duplicate messages dropped: '
        f'count={count} latest_id={message_id[:128]!r}'
        for count in (1, 100, 200)
    ]
