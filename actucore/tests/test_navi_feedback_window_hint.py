"""A measured duration survives plan replacement, but never task/epoch expiry."""
import pytest

from plugins.navi import plugin, policy


def test_shorter_checks_do_not_redate_an_older_longer_duration():
    card = plugin.NaviPlugin({}, executor=None)
    card._odom_max_age_ms = card._config.max_feedback_gap_ms = 250
    scope = card._publication_owner()[:3]
    card._remember_feedback_window(60, 1000, scope)
    card._remember_feedback_window(10, 1100, scope)
    assert card._recent_feedback_window(999) == 0
    assert card._recent_feedback_window(1249) == 60
    assert card._recent_feedback_window(1250) == 0
    card._remember_feedback_window(10, 1250, scope)
    assert card._recent_feedback_window(1250) == 10
    card._remember_feedback_window(60, 1000, scope)
    assert card._recent_feedback_window(1250) == 10


@pytest.mark.parametrize("change", ["state", "epoch", "action"])
def test_task_replacement_cannot_reuse_or_restore_an_old_duration_hint(change):
    card = plugin.NaviPlugin({}, executor=None)
    card._odom_max_age_ms = card._config.max_feedback_gap_ms = 250
    scope = card._publication_owner()[:3]
    card._remember_feedback_window(60, 1000, scope)
    assert card._recent_feedback_window(1000) == 60
    if change == "state":
        card._state = policy.State()
    elif change == "epoch":
        card._cancel_scheduled_motion()
    else:
        card._acp_action_id = "replacement"
    assert card._recent_feedback_window(1010) == 0
    card._remember_feedback_window(200, 1020, scope)
    assert card._recent_feedback_window(1020) == 0
    card._remember_feedback_window(500, 1030, card._publication_owner()[:3])
    assert card._recent_feedback_window(1030) == 250
