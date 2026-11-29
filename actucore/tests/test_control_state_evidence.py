"""Derived state keeps its acquisition clock and has a separate bounded lease."""

from copy import deepcopy
import json

import pytest

from plugins.control_stream.message import build
from plugins.navi import policy
from plugins.navi.plugin import _policy_config


def _evidence(**changes):
    return {
        "schema": "motus.state_evidence/1",
        "capture_stamp_ms": 1000,
        "estimate_stamp_ms": 1800,
        "valid_until_ms": 1950,
        "source": "front_optical",
        "revision": 4,
        **changes,
    }


def _command(**changes):
    return build(seq=2, values=[.3, 0., 0., 0., 0., 0.], mode="twist", dof=6,
                 source="navigation", stamp_ms=1800, obs_stamp_ms=1000,
                 ttl_ms=200, **changes)


def test_derived_state_message_retains_the_oldest_capture_and_owns_its_evidence():
    evidence = _evidence()
    command = _command(state_evidence=evidence)
    evidence["valid_until_ms"] = 9000
    decoded = json.loads(json.dumps(command))
    assert decoded["stamp_ms"] == 1800
    assert decoded["obs_stamp_ms"] == 1000
    assert decoded["state_evidence"] == _evidence()
    assert decoded["ttl_ms"] == 200


def test_ordinary_messages_do_not_claim_derived_state_support():
    assert "state_evidence" not in _command()


@pytest.mark.parametrize("changes", [
    {"schema": "motus.state_evidence/2"},
    {"capture_stamp_ms": 1001},
    {"capture_stamp_ms": True},
    {"estimate_stamp_ms": float("nan")},
    {"estimate_stamp_ms": 999},
    {"estimate_stamp_ms": 1801},
    {"valid_until_ms": 1800},
    {"valid_until_ms": float("inf")},
    {"source": ""},
    {"source": 5},
    {"revision": -1},
    {"revision": True},
])
def test_builder_rejects_evidence_that_cannot_date_this_command(changes):
    with pytest.raises(ValueError, match="state_evidence"):
        _command(state_evidence=_evidence(**changes))


@pytest.mark.parametrize("field", ["capture_stamp_ms", "estimate_stamp_ms", "valid_until_ms",
                                  "source", "revision", "schema"])
def test_builder_does_not_default_a_missing_evidence_field(field):
    evidence = _evidence()
    del evidence[field]
    with pytest.raises(ValueError, match="state_evidence"):
        _command(state_evidence=evidence)


def test_navi_negotiates_evidence_and_revokes_it_on_a_legacy_descriptor():
    config = policy.Config()
    descriptor = {"state_evidence_schema": "motus.state_evidence/1",
                  "rate": {"max_obs_age_ms": 450, "watchdog_ms": 300}}
    original = deepcopy(descriptor)
    policy.adopt_limits(config, descriptor)
    assert config.state_evidence_schema == "motus.state_evidence/1"
    assert config.max_obs_age_ms == 450
    assert descriptor == original
    policy.adopt_limits(config, {"rate": {"max_obs_age_ms": 450}})
    assert config.state_evidence_schema is None


def test_an_unknown_receiver_version_cannot_enable_evidence():
    config = policy.Config()
    policy.adopt_limits(config, {"state_evidence_schema": "motus.state_evidence/9"})
    assert config.state_evidence_schema is None


def test_saved_settings_cannot_assert_receiver_protocol_support():
    config = _policy_config({"state_evidence_schema": "motus.state_evidence/1"})
    assert config.state_evidence_schema is None
