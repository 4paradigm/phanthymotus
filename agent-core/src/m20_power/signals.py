"""Strict decoders for M20 #847 battery.query and native 1002/6 (#739)."""
from dataclasses import dataclass
from math import isfinite


def number(value):
    return type(value) in (int, float) and isfinite(value)


def require(ok, issue):
    if not ok:
        raise ValueError(issue)


def obj(value):
    require(isinstance(value, dict) and not value.get("error")
            and not value.get("isError"), "bad_reply")
    return value


@dataclass(frozen=True)
class Sample:
    soc: int
    received: float
    source: tuple | None
    age: float

    def validate_age(self, elapsed, wall, limit):
        # Includes the whole request and any later preflight calls. Clocks on
        # driver and Core must be synchronized. DDS header epoch is not assumed.
        require(0 <= elapsed and 0 <= self.age <= self.age + elapsed <= limit
                and 0 <= wall - self.received <= limit, "stale")


def battery(reply):
    data = obj(reply)
    require(data.get("state") == "fresh" and data.get("fresh") is True
            and data.get("data_quality") == "valid"
            and type(data.get("reported_slot_count")) is int
            and data["reported_slot_count"] == 2 and data.get("slot_count_issue") is None,
            "invalid_battery")
    slots = data.get("slots")
    require(isinstance(slots, list) and len(slots) == 2, "slot_count")
    values = []
    for index, slot in enumerate(slots):
        slot = obj(slot)
        pct = slot.get("soc_percent")
        require(type(slot.get("slot")) is int and slot["slot"] == index
                and slot.get("state") == "present"
                and type(pct) is int and 0 <= pct <= 100, "invalid_slot")
        for key in ("voltage_v", "nominal_capacity_ah", "remaining_capacity_ah", "current_a"):
            v = slot.get(key)
            require(number(v) and (-327.68 <= v <= 327.67 if key == "current_a"
                                   else 0 <= v <= 655.35), "invalid_reading")
        require(slot["voltage_v"] > 0 and slot["nominal_capacity_ah"] > 0, "empty_slot")
        values.append(pct)
    summary = obj(data.get("summary"))
    require(type(summary.get("min_soc_percent")) is int
            and summary["min_soc_percent"] == min(values)
            and summary.get("present_slot_count") == 2
            and summary.get("soc_difference_percent_points") == abs(values[0]-values[1]),
            "inconsistent_summary")
    received, age = data.get("received_at_unix_s"), data.get("age_s")
    require(number(received) and received > 0 and number(age), "invalid_time")
    stamp = data.get("source_stamp")
    if stamp is not None:
        stamp = obj(stamp)
        sec, ns = stamp.get("sec"), stamp.get("nanosec")
        require(type(sec) is int and type(ns) is int and 0 <= ns < 10**9
                and (sec, ns) > (0, 0), "invalid_source_stamp")
        stamp = (sec, ns)
    return Sample(min(values), received, stamp, age)


def charge_code(reply):
    body = obj(obj(reply).get("PatrolDevice"))
    require(type(body.get("Type")) is int and type(body.get("Command")) is int
            and (body["Type"], body["Command"]) == (1002, 6), "wrong_command")
    items = obj(body.get("Items"))
    basic = obj(items.get("BasicStatus"))
    for row in (reply, body, items, basic):
        for key in ("ErrorCode", "ErrCode", "Code", "Result", "Ret"):
            if key in row:
                require(type(row[key]) in (int, str) and row[key] in (0, "0"), "native_error")
        require(row.get("Error") in (None, False, 0, "0", ""), "native_error")
    charge = basic.get("Charge")
    require(type(charge) is int and 0 <= charge <= 5, "unknown_charge")
    return charge


def audio_path(tts, speaker):
    outputs = obj(tts).get("topic_out")
    require(tts.get("state") == "running" and isinstance(outputs, list)
            and len(outputs) == 1, "tts_not_unique_or_idle")
    out = obj(outputs[0])
    topic = out.get("topic")
    require(out.get("format") == "audio/pcm-16k" and isinstance(topic, str)
            and topic.startswith("/") and obj(speaker).get("state") == "running"
            and speaker.get("input_topic") == topic and not speaker.get("last_error")
            and not speaker.get("session_error") and speaker.get("session_open", True) is True,
            "audio_not_ready")
    return topic
