"""The two adapters share a bounded, per-instance FIFO window and sampled logs."""
from unittest.mock import AsyncMock
import pytest
from channel.adapters.feishu import FeishuAdapter
from channel.adapters.wecom import WecomAdapter


@pytest.mark.parametrize('cls,platform', [(FeishuAdapter, 'feishu'), (WecomAdapter, 'wecom')])
def test_duplicate_contract(cls, platform, capsys):
    first, second = [cls(name, platform, {}, AsyncMock()) for name in ('first', 'second')]
    assert not first._is_duplicate('') and not first._is_duplicate('')
    assert not first._is_duplicate('same') and not second._is_duplicate('same')
    assert first._is_duplicate('same')
    for index in range(512):
        assert not first._is_duplicate(str(index))
    assert first._is_duplicate('0')
    assert not first._is_duplicate('512')
    assert first._is_duplicate('1') and not first._is_duplicate('0')
    assert not first._is_duplicate('1')  # Duplicate hits must not refresh FIFO order.
    capsys.readouterr()
    message_id = '\x00\n' + 'x' * 200
    assert not second._is_duplicate(message_id)
    for _ in range(200):
        assert second._is_duplicate(message_id)
    assert capsys.readouterr().out.splitlines() == [
        f'[{platform}] duplicate messages dropped: count={count} latest_id={message_id[:128]!r}'
        for count in (1, 100, 200)]
