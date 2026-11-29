"""Build one motus.control/1 message.

Separate from the card so the wire format can be tested without ROS, and so the
two fields that are easy to get subtly wrong are in one readable place:

  `stamp_ms` is when this command was generated.
  `obs_stamp_ms` is when the observation it was computed from was captured.

They are not the same number. A command can be freshly generated from an old
picture. The optional, negotiated ``state_evidence`` extension dates a current
state reconstructed from that picture and bounds its validity separately. It
never changes the original ``obs_stamp_ms``. Ordinary commands retain the raw
observation freshness contract.

Spec: phanthymotus-driver/README_dev.md § "Continuous Control".
"""

from __future__ import annotations

from collections.abc import Mapping
import math

SCHEMA = "motus.control/1"
STATE_EVIDENCE_SCHEMA = "motus.state_evidence/1"


def validate_state_evidence(evidence, *, stamp_ms, obs_stamp_ms) -> dict:
    """Own and validate the explicit timing assertion for one generated command.

    A producer must first validate the actual outgoing motion against its
    compensated scene. This checks only the serializable common contract, not
    the physical assertion; the receiver independently checks its live lease.
    """
    if not isinstance(evidence, Mapping) or evidence.get("schema") != STATE_EVIDENCE_SCHEMA:
        raise ValueError("state_evidence.schema is unsupported")
    times = tuple(evidence.get(name) for name in
                  ("capture_stamp_ms", "estimate_stamp_ms", "valid_until_ms"))
    try:
        finite = all(type(value) in (int, float) and math.isfinite(value) for value in times)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("state_evidence timestamps must be finite numbers")
    capture, estimate, until = times
    if capture != obs_stamp_ms or not 0 <= capture <= estimate <= stamp_ms < until:
        raise ValueError("state_evidence timestamps do not cover this command")
    source, revision = evidence.get("source"), evidence.get("revision")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("state_evidence.source must identify the acquisition")
    if type(revision) is not int or revision < 0:
        raise ValueError("state_evidence.revision must be a nonnegative integer")
    return dict(schema=STATE_EVIDENCE_SCHEMA, capture_stamp_ms=capture,
                estimate_stamp_ms=estimate, valid_until_ms=until,
                source=source, revision=revision)


def build(*, seq: int, values, mode: str, dof: int, source: str,
          stamp_ms: int, obs_stamp_ms: int, ttl_ms: int, priority: int = 50,
          gripper=None, chunk_index=None, chunk_size=None, state_evidence=None) -> dict:
    """One command. Every field the receiver checks is required here.

    Nothing is defaulted that the receiver treats as safety-relevant: a missing
    `obs_stamp_ms` or `ttl_ms` would be rejected downstream, and a default
    invented here would only move the mistake somewhere harder to see.
    """
    message = {
        "schema": SCHEMA,
        "seq": int(seq),
        "stamp_ms": int(stamp_ms),
        "obs_stamp_ms": int(obs_stamp_ms),
        "ttl_ms": int(ttl_ms),
        "source": source,
        "priority": int(priority),
        "mode": mode,
        "dof": int(dof),
        "values": [float(v) for v in values],
    }
    if state_evidence is not None:
        message["state_evidence"] = validate_state_evidence(
            state_evidence, stamp_ms=message["stamp_ms"], obs_stamp_ms=message["obs_stamp_ms"])
    if gripper is not None:
        message["gripper"] = float(gripper)
    if chunk_index is not None:
        message["chunk"] = {"index": int(chunk_index),
                            "size": int(chunk_size) if chunk_size is not None else None}
    return message
