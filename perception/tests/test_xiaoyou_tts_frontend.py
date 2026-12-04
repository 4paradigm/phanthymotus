"""CPU-only regressions for Xiaoyou text normalization and source boundaries."""

from types import SimpleNamespace

import pytest

from plugins.xiaoyou_tts.frontend import numbers
from plugins.xiaoyou_tts.frontend.phonemizer import Frontend


@pytest.mark.parametrize(
    "language,text,readings",
    [
        ("zh", "今天是2026.11.20，功耗为1.5kJ，结果 x = 3.5。",
         ("二零二六年十一月二十日", "一点五千焦", "x 等于 三 点 五")),
        ("en", "Today is 2026.11.20. Use 1.5 ms and 2 GB. Solve x = 3.5.",
         ("November twentieth two thousand twenty six", "one point five milliseconds",
          "two gigabytes", "x equals three point five")),
    ],
    ids=["chinese", "english"],
)
def test_dates_units_and_equations_use_the_selected_language(language, text, readings):
    normalized = Frontend.normalize_text(text, language)
    for reading in readings:
        assert reading in normalized


@pytest.mark.parametrize("separator", ["-", "–"])
def test_short_slash_range_follows_a_calendar_field(separator):
    text = f"日期：2027 年 1 月 1 日是周五，1/1{separator}1/3 可以预约讲解。"
    assert Frontend.normalize_text(text, "zh") == (
        "日期:二零二七年一月一日是周五,一月一日至一月三日 可以预约讲解。"
    )


def test_slash_range_still_means_division_in_an_equation():
    assert Frontend.normalize_text("计算 1/1-1/3。", "zh") == "计算 一 除以 一 减 一 除以 三。"


def test_invalid_calendar_date_is_rejected():
    with pytest.raises(numbers.NumericNormalizationError, match="Invalid calendar date"):
        Frontend.normalize_text("日期：2027 年 2 月 29 日。", "zh")


def test_stock_code_retains_digit_identity_instead_of_a_cardinal_reading():
    text = "股票代码 6682.HK，订单金额 6682 元。"
    assert Frontend.normalize_text(text, "zh") == (
        "股票代码 六六八二 HK,订单金额 六千六百八十二 元。"
    )
    assert "six six eight two HK" in Frontend.normalize_text("Stock code 6682.HK.", "en")


def test_normalization_preserves_source_words_for_the_pronunciation_stage():
    text = "华为发布 iPhoneXS 兼容性报告，孩子快乐地长大，一起参观藏文展品并储藏资料。"
    assert Frontend.normalize_text(text) == (
        "华为发布 iPhoneXS 兼容性报告,孩子快乐地长大,一起参观藏文展品并储藏资料。"
    )


@pytest.mark.parametrize(
    "carrier,language",
    [("请打开设置。", "zh"), ("Open the settings.", "en")],
)
def test_identifier_only_input_does_not_replace_the_auto_language(carrier, language):
    literals = "model_v2.4.json。https://example.com/v2.4?q=1/3。192.168.0.1。"
    previous, found = numbers.auto_context_language(carrier)
    assert (previous, found) == (language, True)
    assert numbers.auto_context_language(literals, previous) == (language, False)

    date = "二零二六年十一月二十日" if language == "zh" else "November twentieth two thousand twenty six"
    assert Frontend.normalize_text(literals + "2026.11.20。", auto_fallback=previous) == (
        literals + date + "。"
    )


def test_auto_follows_a_natural_language_switch_within_the_request():
    normalized = Frontend.normalize_text("今天是 2026.11.20。The date is 2026.11.20.")
    assert normalized == (
        "今天是 二零二六年十一月二十日。The date is November twentieth two thousand twenty six."
    )


@pytest.mark.parametrize(
    "text,literal",
    [
        ("Open model.config.json now.", "model.config.json"),
        ("Visit https://example.com/v2.4?q=1/3 next.", "https://example.com/v2.4?q=1/3"),
        ("Access 192.168.0.1 next.", "192.168.0.1"),
        ("Use TensorRT 2.11.0 here.", "TensorRT 2.11.0"),
        ("Set x = 3.5 now.", "x = 3.5"),
    ],
)
def test_safe_split_keeps_a_complete_literal(text, literal):
    left, right = numbers.safe_split(text)
    assert left and right
    assert left + right == text
    assert literal in left or literal in right


@pytest.mark.parametrize(
    "literal,marker,error",
    [
        ("model_v2.4.json", ".", "complete filename"),
        ("https://example.com/v2.4?q=1/3", "?", "complete address"),
        ("TensorRT 2.11.0", ".", "version component sequence"),
    ],
)
def test_semantic_span_cannot_end_inside_a_protected_literal(literal, marker, error):
    normalized = Frontend.normalize_text(f"Check {literal} then continue.", "en")
    end = normalized.index(literal) + literal.index(marker) + 1
    # The frontend must reject the offset before creating or invoking any G2P.
    frontend = Frontend.__new__(Frontend)
    with pytest.raises(ValueError, match=error):
        frontend.phonemize_normalized(normalized, "en", end=end)


def test_phonemizing_a_semantic_span_does_not_normalize_again(monkeypatch):
    frontend = Frontend.__new__(Frontend)
    normalized = Frontend.normalize_text("Check the meter. Use 1.5 ms.", "en")
    start = normalized.index("Use")
    calls = []

    def call_span(text, first, end):
        calls.append((text, first, end))
        return "a", []

    def unexpected_normalization(*args, **kwargs):
        pytest.fail("phonemize_normalized normalized the source a second time")

    frontend.en = SimpleNamespace(call_span=call_span)
    frontend.vocab = {"a": 7}
    monkeypatch.setattr(Frontend, "normalize_text", staticmethod(unexpected_normalization))
    monkeypatch.setattr(numbers, "normalize_context", unexpected_normalization)

    assert frontend.phonemize_normalized(normalized, "en", start=start) == ("a", [7])
    assert calls == [(normalized, start, len(normalized))]
    assert frontend.last_plan["text"] == "Use one point five milliseconds."


def test_updated_lexicon_entries_and_voicepack_contract():
    from plugins.xiaoyou_tts.frontend.phonemizer import EnglishLexiconExtension
    from plugins.xiaoyou_tts.runtime import model_bundle

    assert model_bundle.GLOBAL_STEP == 8000
    assert model_bundle.TERMS_SHA == "702e57cf300e39417e5054d0a3f0f6400bd3e36b240feb08f82c823b83b5024a"
    assert model_bundle.VOICEPACK_LABELS == (
        "台湾腔（悦文）",
        "知性从容",
        "明朗元气",
        "温暖柔和",
        "优雅知性",
        "清晰干练",
    )
    for idx, (vid, label) in enumerate(model_bundle.VOICEPACKS.items()):
        assert model_bundle.resolve_voicepack(label) == vid
        assert model_bundle.resolve_voicepack(vid) == vid
        assert model_bundle.resolve_voicepack(idx) == vid
    assert model_bundle.resolve_voicepack(None) == "01yuewen"
    for bad in (True, "unknown", 6, -1):
        with pytest.raises(ValueError):
            model_bundle.resolve_voicepack(bad)

    lex = EnglishLexiconExtension(
        {
            "schema_version": 1,
            "business_entries": [
                {"text": "Xiaoyou", "phonemes": "ʃjˈWjO", "mode": "fold", "action": "business_override"},
                {"text": "Qwen", "phonemes": "kwˈɛn", "mode": "fold", "action": "business_override"},
            ],
        },
        vocab=set("ʃjˈWjOkwɛn"),
    )
    assert lex._lookup("Xiaoyou") == "ʃjˈWjO"
    assert lex._lookup("xiaoyou") == "ʃjˈWjO"
    assert lex._lookup("Qwen") == "kwˈɛn"
    assert lex._lookup("qwen") == "kwˈɛn"


def test_chinese_phrase_overrides_for_exp8k_lexicon():
    zh = pytest.importorskip("misaki.zh")
    from plugins.xiaoyou_tts.frontend.phonemizer import PolyphoneContextG2P

    g2p = PolyphoneContextG2P(
        lambda text, en_callable=None: ("", []),
        phrase_readings={
            "微调": {"offset": 1, "pinyin": "tiao2"},
            "睡得": {"offset": 1, "pinyin": "de5"},
            "连轴转": {"offset": 2, "pinyin": "zhuan4"},
            "踏实": {"offset": 0, "pinyin": "ta1"},
            "切换": {"offset": 0, "pinyin": "qie1"},
            "框架": {"offset": 0, "pinyin": "kuang4"},
            "主题曲": {"offset": 2, "pinyin": "qu3"},
            "还息": {"offset": 0, "pinyin": "huan2"},
            "微创": {"offset": 1, "pinyin": "chuang1"},
            "长治": {"offset": 0, "pinyin": "chang2"},
            "单先生": {"offset": 0, "pinyin": "shan4"},
            "处在": {"offset": 0, "pinyin": "chu3"},
            "麻将": {"offset": 1, "pinyin": "jiang4"},
        },
    )
    sentence = "昨晚连轴转做完模型微调，今天终于睡得踏实了。请切换框架播放主题曲，按时还息并预约微创；单先生处在长治玩麻将。"
    with g2p.full_context(sentence) as ctx:
        targets = ctx._context.get()["targets"]
    by_char = {sentence[t["position"]]: t for t in targets}
    assert by_char["转"]["pinyin"] == "zhuan4"
    assert by_char["调"]["pinyin"] == "tiao2"
    assert by_char["得"]["pinyin"] == "de5"
    assert by_char["踏"]["pinyin"] == "ta1"
    assert by_char["切"]["pinyin"] == "qie1"
    assert by_char["框"]["pinyin"] == "kuang4"
    assert by_char["曲"]["pinyin"] == "qu3"
    assert by_char["还"]["pinyin"] == "huan2"
    assert by_char["创"]["pinyin"] == "chuang1"
    assert by_char["长"]["pinyin"] == "chang2"
    assert by_char["单"]["pinyin"] == "shan4"
    assert by_char["处"]["pinyin"] == "chu3"
    assert by_char["将"]["pinyin"] == "jiang4"
    for py in ("tiao2", "de5", "zhuan4", "ta1", "qie1", "kuang4", "qu3", "huan2", "chuang1", "chang2", "shan4", "chu3", "jiang4"):
        assert zh.ZHG2P.py2ipa(py)


def test_xiaoyou_voicepack_schema_uses_six_chinese_labels():
    import plugins.tts as tts_mod

    props = tts_mod.TOOLS[0]["configSchema"]["properties"]
    assert "xiaoyou_speaker_id" not in props
    assert props["voicepack"]["enum"] == [
        "台湾腔（悦文）",
        "知性从容",
        "明朗元气",
        "温暖柔和",
        "优雅知性",
        "清晰干练",
    ]
    assert props["voicepack"]["default"] == "台湾腔（悦文）"
    assert props["voicepack"]["scope"] == "shared"
    assert props["voicepack"]["x-show-when"] == {"tts_engine": tts_mod.XIAOYOU_TTS_ENGINE}
    assert "voicepack" in tts_mod._XIAOYOU_CONFIG_KEYS


def test_real_xiaoyou_plugin_threads_voicepack_across_config_info_and_raw(monkeypatch):
    from plugins.xiaoyou_tts import plugin as xiaoyou_plugin_mod

    class StubBackend:
        def __init__(self):
            self.asset_prepare_seconds = 0.0
            self.backend_load_seconds = 0.0
            self.metadata = {"backend": "tensorrt_fp32", "accelerated": True}
            self.calls = []
            self.closed = False

        def warmup(self):
            pass

        def synthesize(self, text, language="auto", speed=1, voicepack=None):
            self.calls.append((text, language, speed, voicepack))
            return b"\x00\x00", 16000

        def close(self):
            self.closed = True

    stub = StubBackend()
    acquire_calls = []

    def fake_acquire(*args, **kwargs):
        acquire_calls.append((args, kwargs))
        return stub

    monkeypatch.setattr(xiaoyou_plugin_mod, "acquire_gpu_backend", fake_acquire)

    plugin = xiaoyou_plugin_mod.TTSPlugin({"engine": "xiaoyou-zh-en", "warmup": False}, executor=None)
    try:
        info = plugin.dispatch("info", {})
        assert info["voicepack"] == "01yuewen"
        assert info["voicepack_label"] == "台湾腔（悦文）"
        assert len(info["voicepacks"]) == 6

        cfg = plugin.dispatch("config", {"voicepack": "知性从容", "language": "zh"})
        assert cfg["status"] == "configured"
        assert cfg["voicepack"] == "02zhushou"
        assert cfg["voicepack_label"] == "知性从容"
        assert plugin.synthesize_raw("你好") == (b"\x00\x00", 16000)
        assert stub.calls[-1] == ("你好", "zh", 1, "02zhushou")

        for label, expected_vid in (
            ("明朗元气", "03yuanqi"),
            ("温暖柔和", "04nuantang"),
            ("优雅知性", "05zhilan"),
            ("清晰干练", "06qingyan"),
        ):
            res = plugin.dispatch("config", {"voicepack": label})
            assert res["status"] == "configured"
            assert res["voicepack"] == expected_vid
            assert res["voicepack_label"] == label
            assert plugin.dispatch("info", {})["voicepack"] == expected_vid

        assert len(acquire_calls) == 1

        bad = plugin.dispatch("config", {"voicepack": "不存在的音色"})
        assert bad["state"] == "error"
        assert plugin.dispatch("info", {})["voicepack"] == "06qingyan"
    finally:
        plugin.shutdown()
    assert stub.closed is True


def test_xiaoyou_release_sources_register_cos_and_modelscope_template():
    import utils.model_downloader as downloader
    from plugins.xiaoyou_tts.runtime import model_bundle

    for jp_major, release in (
        (5, model_bundle._JP5_MODEL_RELEASE),
        (6, model_bundle._MODEL_RELEASE),
    ):
        sources, filename, size, sha256 = model_bundle._release_from_environment(jp_major)
        assert isinstance(sources, list) and len(sources) == 2
        assert sources[0] == f"{downloader.COS_BASE}/xiaoyou01"
        assert "{file}" in sources[1]
        assert release["modelscope_revision"] in sources[1]
        assert filename == release["modelscope_file"]
        assert size == release["asset_bytes"]
        assert sha256 == release["asset_sha256"]
        assert downloader._source_url(sources[0], filename).endswith(f"/xiaoyou01/{filename}")
        ms_url = downloader._source_url(sources[1], filename)
        assert f"FilePath={filename}" in ms_url and "{file}" not in ms_url


def test_ensure_runtime_bundle_uses_shared_verified_bundle_and_stage_cb(monkeypatch, tmp_path):
    from pathlib import Path
    import utils.model_downloader as downloader
    from plugins.xiaoyou_tts.runtime import model_bundle

    calls = []
    stages = []
    progress_events = []

    def fake_ensure_verified_bundle(name, model_dir, base_url, files, progress_cb=None):
        calls.append((name, model_dir, base_url, files, progress_cb))
        assert isinstance(base_url, list) and len(base_url) == 2
        filename, meta = next(iter(files.items()))
        assert meta == {
            "size": model_bundle._MODEL_RELEASE["asset_bytes"],
            "sha256": model_bundle._MODEL_RELEASE["asset_sha256"],
        }
        archive_path = Path(model_dir) / filename
        archive_path.write_bytes(b"fake-archive")
        if progress_cb is not None:
            progress_cb(50, 150.0, 300.0)
        return {filename: str(archive_path)}

    def fake_extract(archive_path, destination, verified_sha=None):
        assert Path(archive_path).is_file()
        stages.append(("extract_called", verified_sha))

    def fake_verified_bundle(root, expected_manifest_sha256):
        stages.append(("verified", str(root), expected_manifest_sha256))
        return root

    monkeypatch.setattr(downloader, "ensure_verified_bundle", fake_ensure_verified_bundle)
    monkeypatch.setattr(model_bundle, "_extract", fake_extract)
    monkeypatch.setattr(model_bundle, "_verified_bundle", fake_verified_bundle)

    target = tmp_path / "xiaoyou_bundle"
    out = model_bundle.ensure_runtime_bundle(
        str(target),
        jetpack_major=6,
        progress_cb=lambda *args: progress_events.append(args),
        stage_cb=lambda stage: stages.append(("stage", stage)),
    )
    assert Path(out) == target.resolve()
    assert len(calls) == 1
    assert calls[0][0] == "xiaoyou01/jp61"
    assert progress_events == [(50, 150.0, 300.0)]
    assert ("stage", "extract") in stages
    assert stages.index(("stage", "extract")) < stages.index(("extract_called", model_bundle._MODEL_RELEASE["asset_sha256"]))


def test_extract_topic_text_rejects_non_string_json_text(caplog):
    from plugins.xiaoyou_tts.plugin import _extract_topic_text

    assert _extract_topic_text('{"text": "你好"}') == "你好"
    assert _extract_topic_text("纯文本") == "纯文本"
    assert _extract_topic_text("123") == "123"
    assert _extract_topic_text("   ") is None
    assert _extract_topic_text('{"text": "   "}') is None

    with caplog.at_level("WARNING"):
        for bad in ('{"text": 42}', '{"text": ["hello"]}', '{"text": null}', "[1, 2]", "true", 42):
            assert _extract_topic_text(bad) is None
    assert "non-string" in caplog.text
