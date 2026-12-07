"""CPU-only behavioral unit tests for plugins.kokoro_multi_frontend."""

from __future__ import annotations

import json
import re
import threading

import pytest

import plugins.kokoro_multi_frontend as kmf


_LANGS = kmf.LANGUAGES


def _build_minimal_lexicon() -> dict:
    """Build a minimal valid normalization lexicon requiring no external downloads."""
    zh_digits = list("零一二三四五六七八九")
    en_digits = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    ja_digits = list("零一二三四五六七八九")
    other_digits = [str(i) for i in range(10)]
    digits = {
        "zh": zh_digits,
        "en": en_digits,
        "ja": ja_digits,
        **{lang: list(other_digits) for lang in ("ru", "de", "fr", "es", "th")},
    }
    letters = {lang: {c: c for c in "abcdefghijklmnopqrstuvwxyz"} for lang in _LANGS}
    base_ops = {
        "positive": "plus",
        "negative": "minus",
        "plus": "plus",
        "minus": "minus",
        "times": "times",
        "divide": "divided by",
        "equals": "equals",
        "less": "less than",
        "greater": "greater than",
        "le": "less than or equal to",
        "ge": "greater than or equal to",
        "ne": "not equal to",
        "approx": "approximately",
        "pm": "plus or minus",
        "point": "point",
        "dot": "dot",
        "underscore": "underscore",
        "dash": "dash",
        "slash": "slash",
        "backslash": "backslash",
        "colon": "colon",
        "power": "to the power of {n}",
        "square": "squared",
        "cube": "cubed",
        "left": "(",
        "right": ")",
    }
    operator_words = {lang: dict(base_ops) for lang in _LANGS}
    operator_words["zh"].update({
        "plus": "加",
        "minus": "减",
        "times": "乘",
        "divide": "除以",
        "equals": "等于",
        "point": "点",
        "dot": "点",
        "dash": "杠",
    })
    operator_words["ja"].update({
        "plus": "たす",
        "minus": "ひく",
        "times": "かける",
        "divide": "わる",
        "equals": "イコール",
        "point": "てん",
        "dot": "てん",
    })
    months_generic = [f"m{i}" for i in range(1, 13)]
    en_months = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    return {
        "normalization": {
            "digits": digits,
            "letters": letters,
            "operator_words": operator_words,
            "version_prefix_words": {
                lang: {"lower": "バージョン" if lang == "ja" else "version", "upper": "VERSION"}
                for lang in _LANGS
            },
            "months": {
                **{lang: months_generic for lang in _LANGS},
                "en": en_months,
            },
            "date_templates": {lang: "{year} {month} {day}" for lang in _LANGS},
            "clock_hour_readings": {
                "ja": [f"{i}じ" for i in range(24)],
            },
            "duration_cues": {lang: [] for lang in _LANGS},
            "ambiguous_clock_cues": {lang: [] for lang in _LANGS},
            "math_cues": {lang: [] for lang in _LANGS},
            "units": {
                "hour": {lang: ["hour", "hours"] for lang in _LANGS},
                "minute": {lang: ["minute", "minutes"] for lang in _LANGS},
                "second": {lang: ["second", "seconds"] for lang in _LANGS},
            },
            "unit_symbol_aliases": {},
            "unit_alias_context": {},
            "literal_symbol_words": {},
            "quantity_templates": {},
        }
    }


@pytest.fixture(autouse=True)
def _minimal_lexicon(tmp_path):
    prev_path = kmf._lexicon_path
    lex_path = tmp_path / "frontend_lexicon.json"
    lex_path.write_text(json.dumps(_build_minimal_lexicon()), encoding="utf-8")
    kmf.configure_lexicon(lex_path)
    try:
        yield lex_path
    finally:
        kmf._lexicon_path = prev_path
        kmf._config.cache_clear()
        kmf._unit_pattern.cache_clear()


class _StubIdentifier:
    def __init__(self, result="en"):
        self.result = result
        self.calls = []

    def classify(self, text):
        self.calls.append(text)
        return self.result, 0.0


def _make_lightweight_frontend(classified="en"):
    frontend = kmf.Frontend.__new__(kmf.Frontend)
    frontend._lock = threading.RLock()
    frontend._terms = re.compile(r"(?!)")
    frontend._entry_languages = {}
    frontend._identifier = _StubIdentifier(classified)
    return frontend


# ── Language detection & ReadingSession fallback ─────────────────────────────


@pytest.mark.parametrize("text,expected", [
    ("สวัสดีครับ", "th"),
    ("こんにちは、世界。", "ja"),
    ("Здравствуйте, как дела?", "ru"),
    ("你好，欢迎使用。", "zh"),
    ("请打开 https://example.com/app.py 文件。", "zh"),
    ("Hallo!", "de"),
    ("Danke.", "de"),
    ("Bonjour.", "fr"),
    ("Merci!", "fr"),
    ("Hola!", "es"),
    ("Gracias.", "es"),
    ("Verifique esto", "es"),
])
def test_language_evidence_scripts_greetings_and_cues(text, expected):
    fe = _make_lightweight_frontend("en")
    assert fe.language_evidence(text) == expected
    assert fe.detect_language(text) == expected


@pytest.mark.parametrize("neutral_text", [
    "https://example.com/app.py",
    "RTX 4090",
    "A1-B2",
    "1 + 2 = 3",
    "2026-12-07",
    "12345",
    "IP 127.0.0.1",
])
def test_language_evidence_masks_neutral_tokens_and_detect_defaults_en(neutral_text):
    fe = _make_lightweight_frontend("de")
    assert fe.language_evidence(neutral_text) is None
    assert fe.detect_language(neutral_text) == "en"
    assert fe._identifier.calls == []


def test_language_evidence_delegates_prose_to_identifier():
    fe = _make_lightweight_frontend("fr")
    assert fe.language_evidence("Ceci est une phrase complète.") == "fr"
    assert len(fe._identifier.calls) == 1


def test_reading_session_fallback_and_commit_semantics():
    fe = _make_lightweight_frontend("en")
    session = kmf.ReadingSession()

    # No prior history -> neutral text defaults to zh.
    assert session.resolve(fe, "2026-12-07", "auto") == "zh"
    session.commit()

    # Pending evidence must not overwrite previous_language until commit().
    assert session.resolve(fe, "Please check the sensors.", "auto") == "en"
    assert session.previous_language is None
    assert session.resolve(fe, "2026-12-07", "auto") == "zh"

    # After committing English, neutral text inherits "en".
    assert session.resolve(fe, "Please check the sensors.", "auto") == "en"
    session.commit()
    assert session.previous_language == "en"
    assert session.resolve(fe, "2026-12-07", "auto") == "en"

    # Explicit preferences override detection and normalize tags cleanly.
    assert session.resolve(fe, "你好", "en_US") == "en"
    session.commit()
    assert session.previous_language == "en"
    assert session.resolve(fe, "12345", "ja") == "ja"

    with pytest.raises(ValueError):
        session.resolve(fe, "hello", "xx")


# ── Notation normalization & protected spans ─────────────────────────────────


def test_protected_spans_detects_urls_paths_flags_and_versions():
    text = "See https://example.com/a/b.py, /var/log/tts.log --port=15720 v2.0.1."
    spans = [text[s:e] for s, e in kmf.protected_spans(text)]
    assert "https://example.com/a/b.py" in spans
    assert "/var/log/tts.log" in spans
    assert "--port=15720" in spans
    assert "v2.0.1" in spans


def test_normalize_notation_japanese_pure_python():
    spoken, notes = kmf.normalize_notation("今日は2026-12-07、09:05、10分、v2.0、IP 127.0.0.1、2 + 3 = 5です。", "ja")
    assert "二千二十六年 じゅうにがつ なのか" in spoken
    assert "9じ ごふん" in spoken
    assert "じゅっぷん" in spoken
    assert "バージョン二てん零" in spoken
    assert "一二七 てん 零 てん 零 てん 一" in spoken
    assert "二たす三イコール五" in spoken
    assert any(n.startswith("notation:iso_date:") for n in notes)
    assert any(n.startswith("notation:math:") for n in notes)


def test_normalize_notation_zh_en_protected_and_ambiguous_paths():
    zh_spoken, zh_notes = kmf.normalize_notation(
        "打开 https://example.com/app.py 使用 C++ 在 2026年 验证码 0123 和 RTX 4090，还有 007 与 3/4。",
        "zh",
    )
    assert "https://example.com/app.py" in zh_spoken
    assert "C++" in zh_spoken
    assert "二零二六" in zh_spoken
    assert "零一二三" in zh_spoken
    assert "RTX 四零九零" in zh_spoken
    assert "007" in zh_spoken
    assert "3/4" in zh_spoken
    assert "notation:protected_literal:https://example.com/app.py" in zh_notes
    assert "notation:programming_language:C++" in zh_notes
    assert "notation:ambiguous_leading_zero_number:007" in zh_notes
    assert "notation:ambiguous_fraction_or_identifier:3/4" in zh_notes

    en_spoken, en_notes = kmf.normalize_notation(
        "RTX 4090 Ti uses code 042 on date is 04/05/2026.",
        "en",
    )
    assert "RTX4090 T I" in en_spoken
    assert "zero four two" in en_spoken
    assert "04/05/2026" in en_spoken
    assert "notation:ambiguous_date_format:04/05/2026" in en_notes

    raw, err_notes = kmf.normalize_notation("hello", "ko")
    assert raw == "hello"
    assert err_notes == ["notation:unsupported_language:ko"]


# ── Sentence splitting & phoneme chunk boundaries ────────────────────────────


def test_first_sentence_parts_boundaries_and_clause_handling():
    assert kmf.first_sentence_parts("First sentence! Second sentence.") == [
        "First sentence!",
        " Second sentence.",
    ]
    assert kmf.first_sentence_parts("Dr. Smith arrived today. Please follow me.") == [
        "Dr. Smith arrived today.",
        " Please follow me.",
    ]
    assert kmf.first_sentence_parts("Version 2.0.1 is ready. Let us go.") == [
        "Version 2.0.1 is ready.",
        " Let us go.",
    ]
    assert kmf.first_sentence_parts("他说（不要在这里切。继续）完成。下一句。") == [
        "他说（不要在这里切。继续）完成。",
        "下一句。",
    ]

    # Short opening greeting stays joined under clause=True; longer clause splits.
    assert kmf.first_sentence_parts("Hello, welcome to the demo.", clause=True) == [
        "Hello, welcome to the demo.",
    ]
    parts = kmf.first_sentence_parts(
        "When the robot enters the hall, please stay clear of the door.",
        clause=True,
        clause_words=4,
    )
    assert len(parts) == 2
    assert parts[0].strip().endswith(",")


def test_phoneme_chunks_preserves_content_and_respects_first_limit():
    unit = "hˈɛloʊ wˈɜːld, "
    phones = (unit * 25).strip()
    chunks = kmf.phoneme_chunks(phones, limit=120, preferred=100, first_limit=48)
    assert len(chunks) > 2
    assert len(chunks[0]) <= 55
    assert any(c.isalpha() for c in chunks[0])
    assert all(len(c) <= 120 for c in chunks)
    assert "".join("".join(c.split()) for c in chunks) == "".join(phones.split())

    with pytest.raises(ValueError):
        kmf.phoneme_chunks(phones, limit=600)
    with pytest.raises(ValueError):
        kmf.phoneme_chunks(phones, limit=80, preferred=100)
    with pytest.raises(ValueError):
        kmf.phoneme_chunks("a" * 50, limit=30, preferred=20)


def test_sentence_phoneme_chunks_packing_and_tail_repack():
    short = kmf.sentence_phoneme_chunks("sˈɛntəns wˈʌn. sˈɛntəns tˈuː.")
    assert short == ["sˈɛntəns wˈʌn. sˈɛntəns tˈuː."]

    long_sent = ("kˈoʊkəɹoʊ " * 26).strip() + "."
    trailing = "ʃˈɔːɹt."
    packed = kmf.sentence_phoneme_chunks(long_sent + " " + trailing, pack_tail=True)
    assert len(packed) >= 2
    assert all(len(c) <= 220 for c in packed)
    assert packed[-1].endswith(trailing)
    unpacked = kmf.sentence_phoneme_chunks(long_sent + " " + trailing, pack_tail=False)
    assert unpacked[-1] == trailing
