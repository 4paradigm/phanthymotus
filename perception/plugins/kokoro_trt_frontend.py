"""Text normalization, pronunciation dictionaries and G2P for the Kokoro TensorRT engines.

Dictionaries and offline language data ship inside each verified model archive
(frontend_lexicon.json, frontend_data/). A model whose vocab lacks the five extra
V20 symbols gets the legacy 114-symbol substitutions. VITS2's numeric text rules
are shared; the acoustic model receives Kokoro's own phonemes.
"""
from __future__ import annotations

from datetime import date
from dataclasses import replace
from decimal import Decimal
from functools import lru_cache
from itertools import accumulate, groupby
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
from unicodedata import category

from plugins.vits2_tts_trt.frontend.math_units import (
    find_spans as find_vits2_measurements,
    has_explicit_math_context,
)
from plugins.vits2_tts_trt.frontend.number_context import find_spans as find_vits2_numbers


_LANGUAGES = {"zh", "en", "ja", "ru", "de", "fr", "es", "th"}
_PHONE_HINT = re.compile(r"\[[^\]\n]+\]\(/[^/\n]+/\)")
_ADDRESS = re.compile(
    r"`[^`\n]+`|(?<!\w)--[A-Za-z][\w-]*(?:=[^\s;,]+)?|"
    r"(?<!\w)-[A-Za-z]\s+[+\-]?\d+(?:\.\d+)?|https?://[^\s<>`]+|www\.[^\s<>`]+|"
    r"[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+|"
    r"(?<!\w)(?:[A-Za-z]:[\\/]|\.?\.?/)[\w./\\+@~%-]+|"
    r"(?<![\w/])[\w.-]+(?:[/\\][\w.+@~-]+)*[/\\][\w.-]+\.[A-Za-z]{1,8}(?!\w)|"
    r"(?<![A-Za-z0-9_.])[A-Za-z0-9_.+-]+\.(?:cfg|conf)(?![A-Za-z0-9_]|\.+[A-Za-z0-9_])|"
    r"(?<![\w.])[\w+-]+(?:\.[\w+-]+)*\.(?:txt|csv|jsonl?|onnx|pt|pth|wav|mp3|py|sh|zip|pdf|md|yaml|yml|log)(?!\w)",
    re.IGNORECASE,
)
_VERSION = re.compile(
    r"(?:(?P<label>\b(?:version|ver\.?|versión|верси(?:я|и|ю|ей|й))\s*|版本\s*|バージョン\s*|เวอร์ชัน\s*|รุ่น\s*)(?P<v1>[vV]?\d+(?:\.\d+)+)|"
    r"(?<![A-Za-z0-9_.])(?P<v2>[vV]\d+(?:\.\d+)+))(?![A-Za-z0-9_]|\.[A-Za-z0-9_])", re.IGNORECASE,
)
_DATE = re.compile(r"(?<![A-Za-z0-9_.\-])\d{4}-\d{2}-\d{2}(?![A-Za-z0-9_\-]|\.[A-Za-z0-9_])")
_DATE_LIKE = re.compile(r"(?<![A-Za-z0-9_])\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?:[-/.]\d+)*(?![A-Za-z0-9_])")
_DATE_ENDPOINT = r"(?:\d{4}[-/.]\d{1,2}[-/.]|\d{1,2}[/.])\d{1,2}"
_ZH_DATE_RANGE = re.compile(r"(?<![A-Za-z0-9_./-])(?P<first>" + _DATE_ENDPOINT
                            + r")[ \t]*[-–—][ \t]*(?P<last>" + _DATE_ENDPOINT
                            + r")(?![A-Za-z0-9_]|[./-]\d)")
_ZH_DATE_CUE = re.compile(r"日期|日程|日历|活动时间|假期|连休|放假|休假|元旦|春节")
_ZH_MONTH_DAY = re.compile(r"(?<![A-Za-z0-9_./+−-])\d{1,2}[./]\d{1,2}(?![A-Za-z0-9_]|[./-]\d)")
_ZH_DATE_LABEL = re.compile(r"(?:日期|日程|日历)[ \t]*(?:(?:是|为)[ \t]*)?[:：]?[ \t]*$")
_ZH_WEEKDAY = r"(?:星期|周|礼拜)[一二三四五六日天]"
_ZH_DATE_WEEKDAY = re.compile(r"[ \t]*(?:(?:是|为)[ \t]*" + _ZH_WEEKDAY
                              + r"(?!\w)|(?:[，,（(][ \t]*)?" + _ZH_WEEKDAY + r")")
_ZH_DECIMAL_LABEL = re.compile(r"(?:小数|偏移|坐标|原点|均值|数值|系数|权重|误差|残差|步长|阈值|基准|读数)[ \t]*(?:(?:是|为)[ \t]*)?[:：]?[ \t]*$")
_AMBIGUOUS_PAIR = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:-\d+|\s*/\s*(?:\d+|[A-Za-z]{1,3}))(?![A-Za-z0-9_.])")
_DOTTED = re.compile(r"(?<![A-Za-z0-9_.])\d{1,4}(?:\.\d{1,4}){2,}(?![A-Za-z0-9_.])")
_CLOCK = re.compile(r"(?<![A-Za-z0-9_:])\d{1,3}:\d{2}(?::\d{2})?(?![A-Za-z0-9_:])")
_FR_CLOCK = re.compile(r"(?<![\w:.,])(?P<h>\d{1,2})[ \t]*h[ \t]*(?P<m>\d{2})(?![\w:]|[.,]\d)")
_FR_METRE = re.compile(r"(?<![\w.,+\-−])(?P<n>[+\-−]?\d+(?:[.,]\d+)?)[ \t]+m(?![\w/^²³])")
_NUM = r"(?:\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?)"
_EN_GROUPED_NUM = r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?"
_EU_GROUPED_DECIMAL = r"[1-9]\d{0,2}(?:\.\d{3})+,\d+"
_EU_GROUPED_INT = r"[1-9]\d{0,2}(?:\.\d{3})+"
_EU_GROUPED_ANY = r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?"
_EN_GROUPED = re.compile(r"(?<![A-Za-z0-9_.,])(?P<n>[+\-−]?" +
                         _EN_GROUPED_NUM + r")(?![A-Za-z0-9_]|[.,]\d)")
_INTEGER_COUNT = re.compile(r"(?<![\w.,])(?P<n>[+\-−]?(?:[1-9]\d{0,2}(?P<sep>[.,])\d{3}"
                            r"(?:(?P=sep)\d{3})*|[1-9]\d{3,}))(?!\w|[.,]\d)")
_SPACE_GROUPED_NUM = r"[1-9]\d{0,2}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?"
_SPACE_GROUPED = re.compile(r"(?<![A-Za-z0-9_.,])(?<!\d )(?<!\d\u00a0)(?<!\d\u202f)"
                            r"(?P<n>[+\-−]?" + _SPACE_GROUPED_NUM +
                            r")(?![A-Za-z0-9_]|[.,]\d|[ \u00a0\u202f]\d)")
_JA_MINUTES = re.compile(r"(?<![A-Za-z0-9_.])(?P<n>\d{1,2})[ \t]*分"
                         r"(?!の[\d〇零一二三四五六七八九十百千万億兆])"
                         r"(?=間|前|後|以上|以下|以内|未満|程度|[^\u4e00-\u9fff]|$)")
_IPV4 = re.compile(r"(?<![A-Za-z0-9_.])(?:\d{1,3}\.){3}\d{1,3}(?![A-Za-z0-9_]|\.\d)")
_IPV4_CUES = {
    "zh": r"(?:CIDR|DNS|IPv4|IP(?:地址)?|地址|节点|主机|服务器|网关|网段|子网|掩码|内网|公网|本机)(?:是|为|為)?",
    "en": r"\b(?:cidr|dns|ipv4|ip|address)(?:[ \t]+(?:address|is|at))?",
    "ja": r"(?:CIDR|DNS|IPv4|IP(?:アドレス)?|アドレス)(?:は|が)?",
    "de": r"\b(?:cidr|dns|ipv4|ip(?:[- ]adresse)?|adresse)(?:[ \t]+(?:ist|lautet))?",
    "fr": r"\b(?:cidr|dns|ipv4|ip|adresse(?:[ \t]+ip)?)(?:[ \t]+(?:d['’]exemple|de[ \t]+(?:test|documentation))){0,2}(?:[ \t]+(?:est|vaut))?",
    "es": r"\b(?:cidr|dns|ipv4|ip|dirección(?:[ \t]+ip)?)(?:[ \t]+de[ \t]+(?:prueba|ejemplo|documentación)){0,2}(?:[ \t]+es)?",
    "ru": r"\b(?:cidr|dns|ipv4|ip(?:[- ]адрес)?|адрес)(?:[ \t]+(?:сервера|хоста|равен))?",
    "th": r"(?:CIDR|DNS|IPv4|IP|ไอพี|ที่อยู่(?:ไอพี)?)(?:คือ|เป็น)?",
}
_EN_MONEY = re.compile(r"(?<![A-Za-z0-9_])(?P<left>[+\-−]?)(?P<c>[$£€])"
                       r"(?P<right>[+\-−]?)(?P<n>" + _EN_GROUPED_NUM + "|" +
                       _NUM + r")(?![A-Za-z0-9_]|[.,]\d)")
_EN_HARDWARE = re.compile(r"(?<![A-Za-z0-9_])(?P<family>RTX|GTX)[ \t]*"
                          r"(?P<n>[1-9]\d{3})(?:[ \t]*(?P<suffix>Ti|SUPER))?"
                          r"(?![A-Za-z0-9_])", re.I)
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])" + _NUM + r"(?![A-Za-z0-9_]|\.[A-Za-z0-9_])")
_CODE = re.compile(r"(?<![A-Za-z0-9_.])(?:[A-Z]+\d[A-Z0-9]*|\d+[A-Z][A-Z0-9]*)"
                   r"(?:[-_][A-Z0-9]+)*(?![A-Za-z0-9_-]|\.[A-Za-z0-9_])")
_GREEK_ZH = {
    "α": "阿尔法", "β": "贝塔", "γ": "伽马", "Γ": "伽马", "δ": "德尔塔", "Δ": "德尔塔",
    "ε": "艾普西隆", "ζ": "泽塔", "η": "伊塔", "θ": "西塔", "Θ": "西塔", "κ": "卡帕",
    "λ": "拉姆达", "Λ": "拉姆达", "μ": "谬", "ν": "纽", "ξ": "克西", "Ξ": "克西",
    "Π": "派", "ρ": "柔", "σ": "西格玛", "Σ": "西格玛", "τ": "陶", "υ": "宇普西隆",
    "φ": "菲", "Φ": "菲", "χ": "卡伊", "ψ": "普西", "Ψ": "普西", "ω": "欧米茄", "Ω": "欧米茄",
}
_GREEK_EN = {
    "α": "alpha", "β": "beta", "γ": "gamma", "Γ": "gamma", "δ": "delta", "Δ": "delta",
    "ε": "epsilon", "ζ": "zeta", "η": "eta", "θ": "theta", "Θ": "theta", "κ": "kappa",
    "λ": "lambda", "Λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "Ξ": "xi",
    "Π": "pi", "ρ": "rho", "σ": "sigma", "Σ": "sigma", "τ": "tau", "υ": "upsilon",
    "φ": "phi", "Φ": "phi", "χ": "chi", "ψ": "psi", "Ψ": "psi", "ω": "omega", "Ω": "omega",
}
_GREEK_CHARS = "".join(_GREEK_ZH)
_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SUBSCRIPT_LETTER = {"ᵢ": "I", "ⱼ": "J", "ₖ": "K", "ₙ": "N"}
_VULGAR_FRAC_ZH = {"½": "二分之一", "¼": "四分之一", "¾": "四分之三", "⅓": "三分之一", "⅔": "三分之二"}
_VULGAR_FRAC_EN = {"½": "one half", "¼": "one quarter", "¾": "three quarters", "⅓": "one third", "⅔": "two thirds"}
_HAT_VAR_ZH = {"ŷ": "Y帽", "x̂": "X帽", "p̂": "P帽"}
_HAT_VAR_EN = {"ŷ": "Y hat", "x̂": "X hat", "p̂": "P hat"}
_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
# Width-fold only fullwidth ASCII alphanumerics & operators (never NFKC, which would turn 2² into 22!).
_FULLWIDTH_SAFE = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ＋－＝＜＞％／",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+-=<>%/",
)
_CIRCLED_ZH = {
    "①": "一，", "②": "二，", "③": "三，", "④": "四，", "⑤": "五，",
    "⑥": "六，", "⑦": "七，", "⑧": "八，", "⑨": "九，", "⑩": "十，",
    "⑪": "十一，", "⑫": "十二，", "⑬": "十三，", "⑭": "十四，", "⑮": "十五，",
    "⑯": "十六，", "⑰": "十七，", "⑱": "十八，", "⑲": "十九，", "⑳": "二十，",
}
_CIRCLED_RE = re.compile("[" + "".join(_CIRCLED_ZH) + "]")
_ROMAN_ZH = {
    "Ⅰ": "一", "Ⅱ": "二", "Ⅲ": "三", "Ⅳ": "四", "Ⅴ": "五",
    "Ⅵ": "六", "Ⅶ": "七", "Ⅷ": "八", "Ⅸ": "九", "Ⅹ": "十", "Ⅺ": "十一", "Ⅻ": "十二",
}
_ROMAN_RE = re.compile("[" + "".join(_ROMAN_ZH) + "]")
_FORMULA_LIKE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[+\-−][ \t]*)?[A-Za-z\u0370-\u03ffŷ0-9₀-₉ᵢⱼₖₙ½¼¾⅓⅔_().√∛'′″]+(?:!(?!=))?"
    r"(?:[²³][A-Za-z\u0370-\u03ffŷ0-9₀-₉ᵢⱼₖₙ½¼¾⅓⅔_().√∛]*|"
    r"[ \t]*(?:>=|<=|!=|[+\-−‑±×·*/÷^=<>≤≥≠≈])[ \t]*[+\-−]?[ \t]*(?:[A-Za-z\u0370-\u03ffŷ0-9₀-₉ᵢⱼₖₙ½¼¾⅓⅔_().√∛²³]|!(?!=))*)+"
    r"|(?<![A-Za-z0-9_])[A-Za-z\u0370-\u03ff]+(?:''|′′|″|['′]|[₀-₉]+|[²³])?[ \t]*\((?:[A-Za-z\u0370-\u03ffŷ0-9₀-₉ᵢⱼₖₙ½¼¾⅓⅔_().+\-−‑±×·*/÷^²³ \t]|!(?!=))+\)(?:!(?!=))?"
)
_TOKEN = re.compile(
    r"log[₀-₉]+|[fghFGH](?:''|′′|″|['′])|[A-Za-zŷ][₀-₉ᵢⱼₖₙ]+|[A-Z]\d(?=[ \t]*=)|"
    + _NUM
    + r"|[½¼¾⅓⅔]|[A-Za-zŷ]+|[" + _GREEK_CHARS + r"π]|>=|<=|!=|(?<=[A-Za-z0-9)])!|[()+\-−±×·*÷/^²³=<>≤≥≠≈√∛]"
)
_COMMA_LANGUAGES = {"de", "fr", "es", "ru"}
_RU_UNIT_ALIASES = {
    "ГБ": "GB", "КБ": "KB", "МБ": "MB", "ТБ": "TB", "ПБ": "PB",
    "ТБ/с": "TB/s", "ГБ/с": "GB/s", "МБ/с": "MB/s", "КБ/с": "KB/s",
    "ГиБ": "GiB", "МиБ": "MiB", "КиБ": "KiB", "ТиБ": "TiB",
    "мс": "ms", "ms": "ms",
    "кВт·ч": "kWh", "кВт": "kW", "Вт": "W",
    "мВт": "mW", "МВт": "MW", "В": "V", "мВ": "mV", "МВ": "MV",
    "А": "A", "мА": "mA", "Гц": "Hz", "кГц": "kHz", "МГц": "MHz",
    "ГГц": "GHz", "кг": "kg", "мг": "mg", "см": "cm",
    "мм": "mm", "км": "km", "мкм": "μm", "кДж": "kJ", "°С": "°C",
}
_COMMA_NUM = _NUM.replace(r"\.", "[.,]")
_COMMA_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])(?<!\d,)" + _COMMA_NUM + r"(?![A-Za-z0-9_]|\.[A-Za-z0-9_])(?!,\d)")
_COMMA_TOKEN = re.compile(_TOKEN.pattern.replace(_NUM, _COMMA_NUM))
_COMMA_FORMULA_LIKE = re.compile(_FORMULA_LIKE.pattern.replace("_().", "_().,"))
_RELATIONS = {"=": "equals", "<": "less", ">": "greater", "≤": "le", "≥": "ge", "≠": "ne", "≈": "approx", "<=": "le", ">=": "ge", "!=": "ne"}
_EN_MATH_COPULAS = {"is", "are", "was", "were"}
_IDENTIFIER_CUES = {
    "zh": r"验证码", "ja": r"認証コード|確認コード", "en": r"verification code",
    "ru": r"проверочный код|код подтверждения|номер заказа", "de": r"Bestätigungscode",
    "fr": r"code de vérification(?: fictif)?|numéro de commande",
    "es": r"código de verificación(?: ficticio)?|número de pedido",
    "th": r"รหัสยืนยัน(?:สมมติ)?(?:ของคุณ)?|หมายเลขคำสั่งซื้อ",
}
_ORDER_CUES = {"zh": r"订单", "fr": r"commande", "es": r"pedido", "de": r"Bestellung"}
_LEADING_ZERO_CODE_CUES = {"fr": r"code", "es": r"código", "de": r"Code"}
_ALPHANUMERIC_CODE_CUES = {
    "zh": r"编号|代号|编码|验证码|型号", "en": r"code|identifier|model(?: number)?",
    "ja": r"コード|識別子|型番", "ru": r"код|модель", "de": r"Code|Modell",
    "fr": r"code|modèle", "es": r"código|modelo", "th": r"รหัส|รุ่น",
}

_lexicon_path = None


def configure_lexicon(path):
    global _lexicon_path
    _lexicon_path = Path(path)
    _config.cache_clear()
    _unit_pattern.cache_clear()


@lru_cache(maxsize=1)
def _config():
    if _lexicon_path is None:
        raise RuntimeError("Kokoro TRT lexicon is not configured")
    cfg = json.loads(_lexicon_path.read_text(encoding="utf-8"))["normalization"]
    # Mathematical variable names must stay in the sentence's language.
    # Unlisted letters otherwise take the English branch in these three G2Ps.
    for language, names in {
        "ja": "エー ビー シー ディー イー エフ ジー エイチ アイ ジェー ケー エル エム エヌ オー ピー キュー アール エス ティー ユー ブイ ダブリュー エックス ワイ ゼット",
        "ru": "а бэ цэ дэ е эф гэ аш и йот ка эль эм эн о пэ ку эр эс тэ у вэ дубльвэ икс игрек зет",
        "th": "เอ บี ซี ดี อี เอฟ จี เอช ไอ เจ เค แอล เอ็ม เอ็น โอ พี คิว อาร์ เอส ที ยู วี ดับเบิลยู เอ็กซ์ วาย แซด",
    }.items():
        for letter, name in zip("abcdefghijklmnopqrstuvwxyz", names.split()):
            cfg["letters"][language].setdefault(letter, name)
    cfg["units"].setdefault("%", {
        "zh": ["百分之"], "en": ["percent"], "ja": ["パーセント"],
        "ru": ["процент", "процента", "процентов"], "de": ["Prozent"],
        "fr": ["pour cent"], "es": ["por ciento"], "th": ["ร้อยละ"]})
    cfg["units"].setdefault("GHz", {
        "zh": ["吉赫兹"], "en": ["gigahertz"], "ja": ["ギガヘルツ"],
        "ru": ["гигагерц", "гигагерца", "гигагерц"], "de": ["Gigahertz"],
        "fr": ["gigahertz"], "es": ["gigahercios"], "th": ["กิกะเฮิรตซ์"]})
    cfg["unit_symbol_aliases"].setdefault("％", "%")
    templates = cfg.setdefault("quantity_templates", {}).setdefault("%", {})
    for lang, template in (("zh", "百分之{number}"), ("th", "ร้อยละ{number}")):
        templates.setdefault(lang, template)
    return cfg


# Chinese counts large quantities in 万/亿: "100亿 kWh". The shared number rules
# read "100亿" first and leave the unit with no number before it, so it was
# spelled out letter by letter ("K W H"). Read the whole quantity here instead.
_ZH_MAGNITUDES = ("万亿", "千亿", "百亿", "十亿", "千万", "百万", "十万", "亿", "万")


@lru_cache(maxsize=1)
def _zh_magnitude_unit_pattern():
    cfg = _config()
    symbols = {unit for unit, forms in cfg["units"].items()
               if "zh" in forms and unit not in {"hour", "minute", "second"}
               and unit not in cfg.get("quantity_templates", {})
               and unit not in cfg.get("contextual_units", {})}
    symbols |= {alias for alias, unit in cfg["unit_symbol_aliases"].items() if unit in symbols}
    names = "|".join(re.escape(symbol) for symbol in sorted(symbols, key=len, reverse=True))
    magnitudes = "|".join(_ZH_MAGNITUDES)
    return re.compile(r"(?<![A-Za-z0-9_.\-−])(?P<n>" + _NUM + r")[ \t]*(?P<mag>" + magnitudes +
                      r")[ \t]*(?P<u>" + names + r")(?![A-Za-z0-9_/^²³]|[.\-][A-Za-z0-9_])")


_ZH_NUMERALS = "零〇一二两三四五六七八九十百千万亿"


_FIXED_YI1_PREFIXES = frozenset({
    "第一", "单一", "统一", "唯一", "归一", "合一", "初一", "周一",
    "专一", "逐一", "之一", "万一",
})
_ORDINAL_YI1_WORDS = frozenset({
    "一月", "一月份", "一日", "一号", "一楼", "一季度",
})


def _numeral_yi(word, phones):
    """一 leading a number changes tone like any other 一: yì before 千/百, yí before 万/亿.

    misaki leaves 一 in any all-numeral word at yī - right for digit strings like
    一二三, wrong for 一千亿, read yī qiān. 十一万 keeps its yī: that 一 is a digit.
    And it gives 一点五 yì, as for 一点儿; a decimal point is followed by a digit.
    Also restores yī where misaki's _yi_sandhi over-mutated non-sandhi 一 inside
    compound words (e.g. 归一化, 统一调度, 单一长会话, 热力学第一定律, 十一月, 二十一日).
    """
    phones = list(phones)
    if word in _ORDINAL_YI1_WORDS and phones and phones[0] in ("yi2", "yi4"):
        phones[0] = "yi1"
    for index, char in enumerate(word[:-1]):
        if char != "一":
            continue
        if index and (word[index - 1] in _ZH_NUMERALS or word[index - 1:index + 1] in _FIXED_YI1_PREFIXES):
            if phones[index] in ("yi2", "yi4"):
                phones[index] = "yi1"
            continue
        if word[index + 1] == "一":
            if phones[index] in ("yi2", "yi4"):
                phones[index] = "yi1"
            continue
        if phones[index] == "yi1" and word[index + 1] in "千百万亿":
            phones[index] = "yi4" if word[index + 1] in "千百" else "yi2"
        elif word[index + 1] == "点" and word[index + 2:index + 3] in tuple(_ZH_NUMERALS):
            # A decimal reads its digits: 一点五 is yī diǎn wǔ. 一点儿 is untouched.
            phones[index] = "yi1"
    return phones


@lru_cache(maxsize=8)
def _unit_pattern(language=""):
    cfg = _config()
    symbols = {unit for unit, forms in cfg["units"].items()
               if unit not in {"hour", "minute", "second"} and (not language or language in forms)}
    symbols |= {alias for alias, unit in cfg["unit_symbol_aliases"].items() if unit in symbols}
    if language == "ru":
        symbols |= _RU_UNIT_ALIASES.keys()
    names = "|".join(re.escape(symbol) for symbol in sorted(symbols, key=len, reverse=True))
    number = r"(?:" + _EN_GROUPED_NUM + "|" + _NUM + ")" if language == "en" else _NUM
    if language == "zh":
        # The ported quantities accept grouping commas without changing other units.
        number = rf"(?:{_EN_GROUPED_NUM}(?=\s*(?:mAh|‰))|{_NUM})"
    if language in _COMMA_LANGUAGES:
        # Preserve the existing separate-number reading of comma lists.
        number = r"(?:(?<!\d,)" + _COMMA_NUM + r"|(?<=\d,)" + _NUM + r")"
    if language in {"de", "es"}:
        number = r"(?:" + _EU_GROUPED_ANY + "|" + number + ")"
    if language in {"fr", "es", "ru"}:
        number = r"(?:" + _SPACE_GROUPED_NUM + "|" + number + ")"
    boundary = r"(?<!\d,)" if language in {"de", "es"} else ""
    left = r"(?<![\w.\-−])" if language == "ru" else r"(?<![A-Za-z0-9_.\-−])"
    right = r"(?!\w|[.\-]\w)" if language == "ru" else r"(?![A-Za-z0-9_]|[.\-][A-Za-z0-9_])"
    quotes = (('"', '"'), ("“", "”"), ("„", "“"), ("«", "»"))
    opening = "|".join(f"(?P<q{index}>{start})" for index, (start, _) in enumerate(quotes))
    closing = "".join(f"(?(q{index}){end})" for index, (_, end) in enumerate(quotes))
    return re.compile(left + boundary + r"(?P<n>[+\-−]?" + number +
        r")\s*(?:" + opening + r")?(?P<u>" + names + r")" + closing + right)


def protected_spans(text: str) -> list[tuple[int, int]]:
    """Original-text offsets for addresses, paths, filenames, code and versions.

    Protect these when matching lexical aliases; nothing is removed or replaced.
    The normalizer separately handles explicit versions as typed numeric spans.
    """
    spans = [(m.start(), m.end()) for m in _address_matches(text)]
    spans += [(m.start(), m.end()) for m in _VERSION.finditer(text)]
    return sorted(spans)


def _address_matches(text):
    hints = [m.span() for m in _PHONE_HINT.finditer(text)]
    for match in _ADDRESS.finditer(text):
        if any(match.start() < end and match.end() > start for start, end in hints):
            continue
        # The sentence following a URL/path is not part of that literal.
        end = match.start() + len(match.group().rstrip(".,!?;，。！？；"))
        if end < match.end():
            match = _ADDRESS.match(text, match.start(), end)
            if match is None:
                continue
        # A single /x or /2 after a numeric operand, closing paren, power, subscript, or unit symbol is division/rate, not a root path.
        if re.fullmatch(r"/[A-Za-z0-9]{1,3}", match.group()) and re.search(r"[\d)²³₀-₉ᵢⱼₖₙ℃°%‰]\s*$", text[:match.start()]):
            continue
        # A CJK per-period suffix like /天, /年, /月 after %, ％, ‰ is a rate, never a Unix root path.
        if re.fullmatch(r"/[\u4e00-\u9fff]{1,3}", match.group()) and re.search(r"[%％‰\d]\s*$", text[:match.start()]):
            continue
        # 6-digit uppercase Shanghai A-share stock ticker (e.g. 600519.SH) is not a shell script filename.
        if re.fullmatch(r"\d{6}\.SH", match.group()):
            continue
        yield match


def _join(parts, language):
    return ("" if language in {"zh", "ja", "th"} else " ").join(parts)


def _context(text, start, end):
    """Do not borrow a semantic cue from a neighbouring sentence/clause."""
    left = re.split(r"[;；。!?？！\n]", text[max(0, start-64):start])[-1]
    right = re.split(r"[;；。!?？！\n]", text[end:end+40])[0]
    return (left + text[start:end] + right).lower()


def _ja_integer(value):
    if not 0 <= value < 10**16:
        raise ValueError("Japanese cardinal outside supported range")
    if value == 0:
        return "零"
    digits = "零一二三四五六七八九"
    groups = []
    for group_unit in ("", "万", "億", "兆"):
        group, value = value % 10000, value // 10000
        if group:
            words = ""
            for power, unit in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
                digit, group = divmod(group, power)
                if digit:
                    words += ("" if digit == 1 and power > 1 else digits[digit]) + unit
            groups.append(words + group_unit)
    return "".join(reversed(groups))


def _ja_minutes(value):
    """Read ordinary 0–99 minute counters; spaces keep kana suffixes separate."""
    if value >= 100:
        return _ja_integer(value) + "分"
    tens, ones = divmod(value, 10)
    if value and not ones:
        reading = (_ja_integer(tens) if tens > 1 else "") + "じゅっぷん"
    else:
        endings = ("れいふん", "いっぷん", "にふん", "さんぷん", "よんぷん",
                   "ごふん", "ろっぷん", "ななふん", "はっぷん", "きゅうふん")
        reading = (_ja_integer(tens * 10) if tens else "") + endings[ones]
    return " " + reading + " "


def _integer(value, language, **kwargs):
    if language == "zh":
        from cn2an import an2cn
        return an2cn(str(value))
    if language == "ja":
        return _ja_integer(value)
    from num2words import num2words
    return num2words(value, lang=language, **kwargs)


def _digits(value, language, cfg):
    return _join([cfg["digits"][language][int(c)] for c in value], language)


def _number(value, language, cfg):
    value = str(value).replace("−", "-")
    if language in {"fr", "es", "ru"}:
        value = re.sub(r"[ \u00a0\u202f]", "", value)
    if language == "en" and re.fullmatch(r"[+\-]?" + _EN_GROUPED_NUM, value):
        value = value.replace(",", "")
    if language in {"de", "es"} and re.fullmatch(r"[+\-]?" + _EU_GROUPED_ANY, value):
        value = value.replace(".", "")
    if language in _COMMA_LANGUAGES:
        value = value.replace(",", ".")
    if value[:1] in {"-", "+"}:
        key = "negative" if value[0] == "-" else "positive"
        return _join([cfg["operator_words"][language][key], _number(value[1:], language, cfg)], language)
    if "e" in value.lower():
        mantissa, exponent = re.split("[eE]", value)
        return _join([_number(mantissa, language, cfg), cfg["operator_words"][language]["times"],
                      _power(_integer(10, language), _number(str(int(exponent)), language, cfg), language, cfg)], language)
    if "." in value:
        if language == "ru":
            return _integer(value, language)
        whole, fraction = value.split(".")
        return _join([_integer(int(whole), language), cfg["operator_words"][language]["point"],
                      _digits(fraction, language, cfg)], language)
    return _integer(int(value), language)


def _power(base, exponent, language, cfg):
    pattern = cfg["operator_words"][language]["power"]
    return _join([base, pattern.replace("{n}", exponent)], language)


def _unit_form(forms, value, language):
    raw = value.replace("−", "-")
    if language in {"fr", "es", "ru"}:
        raw = re.sub(r"[ \u00a0\u202f]", "", raw)
    if language == "en" and re.fullmatch(r"[+\-]?" + _EN_GROUPED_NUM, raw):
        raw = raw.replace(",", "")
    if language in {"de", "es"} and re.fullmatch(r"[+\-]?" + _EU_GROUPED_ANY, raw):
        raw = raw.replace(".", "")
    number = Decimal(raw.replace(",", ".") if language in _COMMA_LANGUAGES else raw)
    if len(forms) == 1:
        return forms[0]
    if language == "ru":
        if number != int(number) or "." in value or "," in value:
            return forms[1] if len(forms) > 1 else forms[0]
        n = abs(int(number))
        return forms[0] if n % 10 == 1 and n % 100 != 11 else forms[1] if n % 10 in {2, 3, 4} and n % 100 not in {12, 13, 14} else forms[2]
    return forms[0] if abs(number) == 1 else forms[-1]


def _quantity(value, unit, language, cfg, genitive_decimal=False):
    if language == "ja" and unit == "minute" and value.isdigit():
        return _ja_minutes(int(value))
    if language == "zh":
        value = value.replace(",", "")
    elif language in {"fr", "es", "ru"}:
        value = re.sub(r"[ \u00a0\u202f]", "", value)
    words = _number(value, language, cfg)
    if genitive_decimal:
        whole, fraction = re.split(r"[.,]", value)
        singular = lambda n: n % 10 == 1 and n % 100 != 11
        words = " ".join([
            _integer(int(whole), "ru", gender="f", case="g"),
            "целой" if singular(int(whole)) else "целых",
            _integer(int(fraction), "ru", gender="f", case="g"),
            _integer(10 ** len(fraction), "ru", to="ordinal", gender="f", case="g",
                     plural=not singular(int(fraction)))])
    if language == "de" and re.fullmatch(r"[+\-−]?1", value):
        words = re.sub(r"eins$", "eine" if unit in {"hour", "minute", "second"} else "ein", words)
    if language == "ru" and unit in {"minute", "second"} and re.fullmatch(r"\d+", value):
        words = _integer(int(value), language, gender="feminine")
    if language == "ru" and unit == "ms" and re.fullmatch(r"[+\-−]?\d+", value):
        words = _integer(int(value.replace("−", "-")), language, gender="feminine")
        if value.startswith("+"):
            words = _join([cfg["operator_words"][language]["positive"], words], language)
    if language == "fr" and unit in {"hour", "minute", "second"} and re.fullmatch(r"[+\-−]?\d+", value):
        words = re.sub(r"\bun$", "une", words)
    if language == "es" and re.fullmatch(r"[+\-−]?\d+", value):
        if unit == "hour":
            words = re.sub(r"uno$", "una", words)
        else:
            words = re.sub(r"veintiuno$", "veintiún", words)
            words = re.sub(r"uno$", "un", words)
    forms = (["милли" + form for form in cfg["units"]["second"]["ru"]]
             if language == "ru" and unit == "ms" else cfg["units"][unit][language])
    unit_words = _unit_form(forms, value, language)
    if unit in {"m²", "m³"} and language == "ru" and re.search(r"[.,]", value):
        unit_words = unit_words.replace("квадратных", "квадратного").replace("кубических", "кубического")
    if (unit in {"m²", "m³", "m/s", "km/h", "MB", "MB/s", "Mbps", "Gbps", "°C", "°F"} and language == "fr" and
            abs(Decimal(value.replace("−", "-").replace(",", "."))) < 2):
        unit_words = forms[0]
    template = cfg.get("quantity_templates", {}).get(unit, {}).get(language)
    if template:
        if language == "zh" and unit == "%" and words and words[0] in ("正", "负"):
            return words[0] + template.format(number=words[1:], unit=unit_words)
        return template.format(number=words, unit=unit_words)
    return _join([words, unit_words], language)


def _ja_month_day(month, day):
    months = ("いち", "に", "さん", "し", "ご", "ろく", "しち", "はち", "く", "じゅう", "じゅういち", "じゅうに")
    days = ("ついたち", "ふつか", "みっか", "よっか", "いつか", "むいか", "なのか", "ようか", "ここのか", "とおか",
            "じゅういちにち", "じゅうににち", "じゅうさんにち", "じゅうよっか", "じゅうごにち", "じゅうろくにち",
            "じゅうしちにち", "じゅうはちにち", "じゅうくにち", "二十日", "にじゅういちにち", "にじゅうににち",
            "にじゅうさんにち", "にじゅうよっか", "にじゅうごにち", "にじゅうろくにち", "にじゅうしちにち",
            "にじゅうはちにち", "にじゅうくにち", "さんじゅうにち", "さんじゅういちにち")
    return f"{months[month-1]}がつ {days[day-1]}"


def _date(raw, language, cfg, *, german_dative=False, russian_accusative=False):
    year, month, day = map(int, raw.split("-"))
    date(year, month, day)  # Gregorian validation, including leap years.
    if language == "zh":
        return f"{_digits(str(year), language, cfg)}年{_integer(month, language)}月{_integer(day, language)}日"
    if language == "ja":
        return f"{_integer(year, language)}年 {_ja_month_day(month, day)}"
    if language == "ru":
        d = _integer(day, language, to="ordinal", gender="neuter",
                     case="accusative" if russian_accusative else "genitive")
        y = _integer(year, language, to="ordinal", case="genitive")
        return f"{d} {cfg['months'][language][month-1]} {y} года"
    d = _integer(day, language, to="ordinal") if language in {"en", "de"} else _integer(day, language)
    if language == "de":
        d += "n" if german_dative else "r"
    if language == "fr" and day == 1:
        d = "premier"
    return cfg["date_templates"][language].format(day=d, month=cfg["months"][language][month-1], year=_integer(year, language))


def _zh_date_range(first, last, cfg):
    start, end = (tuple(map(int, re.split(r"[-/.]", endpoint))) for endpoint in (first, last))
    start_has_year, end_has_year = len(start) == 3, len(end) == 3
    rolls_over = end[-2:] < start[-2:]
    year = start[0] if start_has_year else 2000
    if end_has_year and not start_has_year:
        year = end[0] - rolls_over
    end_year = end[0] if end_has_year else year + (start_has_year and rolls_over)
    left = _date(f"{year}-{start[-2]}-{start[-1]}", "zh", cfg)
    right = _date(f"{end_year}-{end[-2]}-{end[-1]}", "zh", cfg)
    return (left if start_has_year else left.partition("年")[2]) + "到" + (
        right if end_has_year or end_year != year else right.partition("年")[2])


def _clock(raw, duration, language, cfg):
    values = list(map(int, raw.split(":")))
    if any(v > 59 for v in values[1:]) or (not duration and values[0] > 23):
        raise ValueError("invalid clock/duration fields")
    if duration:
        units = ["minute", "second"] if len(values) == 2 else ["hour", "minute", "second"]
        return _join([_quantity(str(v), u, language, cfg) for v, u in zip(values, units) if v or not any(values)], language)
    hour, minute = values[:2]
    if language == "en":
        result = _integer(hour, language)
        result += " " + (("oh " if minute < 10 else "") + _integer(minute, language) if minute else "o'clock")
    elif language in {"zh", "ja"}:
        result = _integer(hour, language) + "点" if language == "zh" else cfg["clock_hour_readings"]["ja"][hour]
        if language == "ja":
            result += _ja_minutes(minute) if minute or len(values) == 3 else "ちょうど"
        else:
            result += ("零" if 0 < minute < 10 else "") + _integer(minute, language) + "分" if minute or len(values) == 3 else "整"
    elif language == "de":
        result = ("ein" if hour == 1 else _integer(hour, language)) + " Uhr" + (" " + _integer(minute, language) if minute else "")
    elif language == "fr" and minute == 0 and len(values) == 2:
        result = {0: "minuit", 12: "midi"}.get(hour) or _quantity(str(hour), "hour", language, cfg)
    elif language == "th":
        result = _integer(hour, language) + "นาฬิกา" + (_integer(minute, language) + "นาที" if minute else "")
    else:
        result = _join([_quantity(str(hour), "hour", language, cfg), _quantity(str(minute), "minute", language, cfg)], language)
    if len(values) == 3:
        result = _join([result, _quantity(str(values[2]), "second", language, cfg)], language)
    return result


class _MathParser:
    """Small expression AST with retained parentheses; no eval or Python code."""
    def __init__(self, tokens):
        self.tokens, self.pos = tokens, 0

    def expression(self, minimum=0):
        if self.pos >= len(self.tokens):
            raise ValueError("missing operand")
        token = self.tokens[self.pos]
        self.pos += 1
        if token in {"+", "-", "−", "±"}:
            node = ("unary", token, self.expression(25))
        elif token == "√":
            argument = self.expression(30)
            node = ("function", "sqrt", argument[1] if argument[0] == "group" else argument)
        elif token == "∛":
            argument = self.expression(30)
            node = ("function", "cbrt", argument[1] if argument[0] == "group" else argument)
        elif token == "(":
            node = ("group", self.expression())
            if self.pos >= len(self.tokens) or self.tokens[self.pos] != ")":
                raise ValueError("unbalanced parentheses")
            self.pos += 1
        elif re.fullmatch(r"log[₀-₉]+", token.lower()) and self.pos < len(self.tokens):
            base_digits = token[3:].translate(_SUBSCRIPT_MAP)
            if self.tokens[self.pos] == "(":
                self.pos += 1
                argument = self.expression()
                if self.pos >= len(self.tokens) or self.tokens[self.pos] != ")":
                    raise ValueError("unbalanced log argument")
                self.pos += 1
            else:
                argument = self.expression(30)
            node = ("log_base", base_digits, argument)
        elif token.lower() in {"sin", "cos", "tan"} and self.pos < len(self.tokens) and self.tokens[self.pos] in {"²", "³"}:
            exp_tok = self.tokens[self.pos]
            self.pos += 1
            if self.pos < len(self.tokens) and self.tokens[self.pos] == "(":
                self.pos += 1
                argument = self.expression()
                if self.pos >= len(self.tokens) or self.tokens[self.pos] != ")":
                    raise ValueError("unbalanced trig argument")
                self.pos += 1
                fn_node = ("function", token.lower(), argument)
            elif self.pos < len(self.tokens):
                argument = self.expression(30)
                fn_node = ("function_bare", token.lower(), argument)
            else:
                raise ValueError("missing trig argument")
            node = ("binary", "^", fn_node, ("atom", "2" if exp_tok == "²" else "3"))
        elif (token.lower() in {"f", "g", "h", "o", "p", "q", "sin", "cos", "tan", "cot", "csc", "sec", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "log", "ln", "sqrt"} or token in {"σ", "φ", "ψ"} or re.fullmatch(r"[fghFGH](?:''|′′|″|['′])", token)) and self.pos < len(self.tokens) and self.tokens[self.pos] == "(":
            self.pos += 1
            argument = self.expression()
            if self.pos >= len(self.tokens) or self.tokens[self.pos] != ")":
                raise ValueError("unbalanced function argument")
            self.pos += 1
            node = ("function", token.lower(), argument)
        elif token.lower() in {"sin", "cos", "tan", "cot", "csc", "sec", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "log", "ln"} and self.pos < len(self.tokens) and re.fullmatch(r"[A-Za-zŷ][₀-₉ᵢⱼₖₙ]*|[" + _GREEK_CHARS + r"π]|" + _NUM, self.tokens[self.pos]):
            argument = self.expression(30)
            node = ("function_bare", token.lower(), argument)
        elif (re.fullmatch(_NUM, token) or token in _VULGAR_FRAC_ZH
              or re.fullmatch(r"[A-Za-zŷ][₀-₉ᵢⱼₖₙ]+|[A-Z]\d|[A-Za-zŷ]{1,3}|[" + _GREEK_CHARS + r"π]", token)):
            node = ("atom", token)
        else:
            raise ValueError("unsupported operand")
        while self.pos < len(self.tokens):
            op = self.tokens[self.pos]
            if op == "!":
                if 45 < minimum:
                    break
                self.pos += 1
                node = ("postfix", "!", node)
                continue
            # Implicit product: numeric/vulgar-frac coefficient, pi/Greek, subscripted atom (v₀t, m₁m₂),
            # power term (I²Rt), single var before Greek/pi/bare-func (hν, iπ, p log p), or before '('.
            _is_var = bool(re.fullmatch(r"[A-Za-zŷ][₀-₉ᵢⱼₖₙ]+|[A-Za-zŷ]{1,2}|[" + _GREEK_CHARS + r"π]", op))
            _is_bare_func = op.lower() in {"sin", "cos", "tan", "log", "ln"} or bool(re.fullmatch(r"log[₀-₉]+", op.lower())) or op in {"√", "∛"}
            _is_sub_atom = bool(node[0] == "atom" and re.fullmatch(r"[A-Za-zŷ][₀-₉ᵢⱼₖₙ]+", node[1]))
            implicit = (
                (node[0] == "atom" and (re.fullmatch(_NUM, node[1]) or node[1] in _VULGAR_FRAC_ZH or node[1] in {"π", "pi"} or node[1] in _GREEK_ZH or _is_sub_atom) and (_is_var or _is_bare_func or op == "("))
                or (node[0] == "atom" and re.fullmatch(r"[A-Za-z]", node[1]) and (_is_bare_func or op in _GREEK_ZH or op == "π" or op == "("))
                or (node[0] in {"implicit_mul", "group", "function", "postfix"} and (_is_var or _is_bare_func or op == "("))
                or (node[0] == "binary" and node[1] == "^" and (_is_var or _is_bare_func or op == "("))
            )
            precedence = 25 if implicit else {"+": 10, "-": 10, "−": 10, "±": 10, "*": 20, "×": 20, "·": 20, "/": 20, "÷": 20, "^": 40, "²": 40, "³": 40}.get(op, -1)
            if precedence < minimum:
                break
            if implicit:
                node = ("implicit_mul", node, self.expression(precedence + 1))
                continue
            self.pos += 1
            right = ("atom", "2" if op == "²" else "3") if op in {"²", "³"} else self.expression(precedence if op == "^" else precedence + 1)
            node = ("binary", "^" if op in {"²", "³"} else op, node, right)
        return node

    def parse(self):
        left = self.expression()
        while self.pos < len(self.tokens) and self.tokens[self.pos] in _RELATIONS:
            relation = self.tokens[self.pos]
            self.pos += 1
            left = ("relation", relation, left, self.expression())
        if self.pos != len(self.tokens):
            raise ValueError("unsupported expression")
        return left


def _speak_math(node, language, cfg):
    words = cfg["operator_words"][language]
    kind = node[0]
    if kind == "atom":
        atom = node[1]
        if atom in {"π", "pi"}:
            return cfg["constant_words"]["π"][language]
        if atom in _VULGAR_FRAC_ZH:
            return _VULGAR_FRAC_ZH[atom] if language == "zh" else _VULGAR_FRAC_EN[atom]
        if atom in _HAT_VAR_ZH:
            return _HAT_VAR_ZH[atom] if language == "zh" else _HAT_VAR_EN[atom]
        if atom in _GREEK_ZH:
            return _GREEK_ZH[atom] if language == "zh" else _GREEK_EN[atom]
        sub_m = re.fullmatch(r"([A-Za-zŷ])([₀-₉ᵢⱼₖₙ]+)", atom)
        if sub_m:
            base_raw = sub_m[1]
            if base_raw in _HAT_VAR_ZH:
                base_letter = _HAT_VAR_ZH[base_raw] if language == "zh" else _HAT_VAR_EN[base_raw]
            else:
                base_letter = cfg["letters"][language].get(base_raw.lower(), base_raw.upper() if language == "zh" else base_raw)
            sub_raw = sub_m[2]
            if all(c in "₀₁₂₃₄₅₆₇₈₉" for c in sub_raw):
                sub_digits = sub_raw.translate(_SUBSCRIPT_MAP)
                sub_spoken = _digits(sub_digits, language, cfg) if len(sub_digits) > 1 else _number(sub_digits, language, cfg)
            else:
                sub_spoken = " ".join(
                    _SUBSCRIPT_LETTER[c] if c in _SUBSCRIPT_LETTER else _number(c.translate(_SUBSCRIPT_MAP), language, cfg)
                    for c in sub_raw
                )
            return base_letter + " " + sub_spoken
        ld_m = re.fullmatch(r"([A-Z])(\d)", atom)
        if ld_m:
            base_letter = cfg["letters"][language].get(ld_m[1].lower(), ld_m[1])
            return base_letter + " " + _number(ld_m[2], language, cfg)
        letters = cfg["letters"][language]
        if atom[0].isdigit():
            return _number(atom, language, cfg)
        spelled = [letters.get(c.lower(), c.upper() if language == "zh" else c) for c in atom]
        if language == "zh" and all(s.isascii() and s.isalpha() for s in spelled):
            return " ".join(spelled)
        return _join(spelled, language)
    if kind == "group":
        return _join([words["left"], _speak_math(node[1], language, cfg), words["right"]], language)
    if kind == "postfix" and node[1] == "!":
        inner = _speak_math(node[2], language, cfg)
        return (inner + "的阶乘") if language == "zh" else (inner + " factorial")
    if kind == "log_base":
        base_s = _number(node[1], language, cfg)
        arg_s = _speak_math(node[2], language, cfg)
        return f"以{base_s}为底{arg_s}的对数" if language == "zh" else f"log base {base_s} of {arg_s}"
    if kind in {"function", "function_bare"}:
        _ext_fn = {
            "zh": {"arcsin": "反正弦", "arccos": "反余弦", "arctan": "反正切", "cot": "余切", "csc": "余割", "sec": "正割", "sinh": "双曲正弦", "cosh": "双曲余弦", "tanh": "双曲正切"},
            "en": {"arcsin": "arc sine", "arccos": "arc cosine", "arctan": "arc tangent", "cot": "cotangent", "csc": "cosecant", "sec": "secant", "sinh": "hyperbolic sine", "cosh": "hyperbolic cosine", "tanh": "hyperbolic tangent"},
        }
        names = {**_ext_fn.get(language, {}), **cfg.get("math_function_words", {}).get(language, {})}
        fn = node[1]
        if fn == "cbrt":
            arg = _speak_math(node[2], language, cfg)
            return ("三次根号下" + arg) if language == "zh" else ("cube root of " + arg)
        if re.fullmatch(r"[fgh](?:''|′′|″)", fn):
            base = cfg["letters"][language].get(fn[0], fn[0].upper() if language == "zh" else fn[0])
            name = (base + " 双撇") if language == "zh" else (base + " double prime")
        elif re.fullmatch(r"[fgh]['′]", fn):
            base = cfg["letters"][language].get(fn[0], fn[0].upper() if language == "zh" else fn[0])
            name = (base + " 撇") if language == "zh" else (base + " prime")
        elif fn in _GREEK_ZH:
            name = _GREEK_ZH[fn] if language == "zh" else _GREEK_EN[fn]
        else:
            if len(fn) > 1 and fn not in names:
                raise ValueError("function pronunciation is not configured")
            name = names.get(fn, cfg["letters"][language].get(fn, fn.upper() if language == "zh" else fn))
        arg = _speak_math(node[2], language, cfg)
        if kind == "function_bare":
            return _join([name, arg], language)
        if language == "zh":
            if fn == "sqrt":
                return "根号下" + arg
            if node[2][0] == "atom" and (
                fn in {"f", "g", "h", "p", "q", "σ", "φ", "ψ", "sin", "cos", "tan", "cot", "csc", "sec", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "log", "ln"}
                or re.fullmatch(r"[fgh](?:''|′′|″|['′])", fn)
            ):
                if name.isascii() and name.isalpha() and arg.isascii() and arg.isalpha():
                    return name + " " + arg
                if re.fullmatch(r"[fgh](?:''|′′|″|['′])", fn):
                    return name + " " + arg
                return _join([name, arg], language)
        return _join([name, words["left"], arg, words["right"]], language)
    if kind == "unary":
        operand = _speak_math(node[2], language, cfg)
        if node[2][0] == "relation" or (node[2][0] == "binary" and node[2][1] in {"+", "-", "−", "±"}):
            operand = _join([words["left"], operand, words["right"]], language)
        return _join([words["pm" if node[1] == "±" else "positive" if node[1] == "+" else "negative"], operand], language)
    if kind == "implicit_mul":
        left, right = _speak_math(node[1], language, cfg), _speak_math(node[2], language, cfg)
        return _join([left, right], language) if language in {"zh", "en"} else _join([left, words["times"], right], language)
    op, left, right = node[1], _speak_math(node[2], language, cfg), _speak_math(node[3], language, cfg)
    if op == "^":
        if node[3] in {("atom", "2"), ("atom", "3")}:
            return _join([left, words["square" if node[3][1] == "2" else "cube"]], language)
        if node[3][0] == "group" and node[3][1][0] in {"atom", "unary", "implicit_mul"}:
            right = _speak_math(node[3][1], language, cfg)
        elif node[3][0] == "binary":
            right = _join([words["left"], right, words["right"]], language)
        return _power(left, right, language, cfg)
    key = _RELATIONS[op] if kind == "relation" else {"+": "plus", "-": "minus", "−": "minus", "±": "pm", "*": "times", "×": "times", "·": "times", "/": "divide", "÷": "divide"}[op]
    return _join([left, words[key], right], language)


def normalize_notation(text: str, language: str, *, lexical_spans=()) -> tuple[str, list[str]]:
    """Return spoken input plus decision notes; preserve uncertain source spans."""
    language = language.lower().split("-")[0].split("_")[0]
    notes, spans = [], []
    if language not in _LANGUAGES:
        return text, [f"notation:unsupported_language:{language}"]
    try:
        cfg = _config()
    except (OSError, KeyError, ValueError) as exc:
        return text, [f"notation:configuration_unavailable:{type(exc).__name__}"]
    number_pattern, token_pattern, formula_pattern = ((_COMMA_NUMBER, _COMMA_TOKEN, _COMMA_FORMULA_LIKE)
        if language in _COMMA_LANGUAGES else (_NUMBER, _TOKEN, _FORMULA_LIKE))
    if language == "ru":
        number_pattern = re.compile(r"(?<![\w.,])" + _COMMA_NUM + r"(?!\w|[.,]\d)")
    cues = [re.escape(cue) for cue in cfg.get("unit_identifier_cues", {}).get(language, [])]
    cues.extend(re.escape(cue) for cue in cfg.get("numeric_identifier_prefixes", {}).get(language, []))
    cues.append(_IDENTIFIER_CUES[language])
    bridge = {"zh": "是|为|為", "en": "is|are", "ja": "は|が", "de": "lautet|ist",
              "fr": "est", "es": "es", "th": "คือ|เป็น"}.get(language)
    gap = r"[ \t]*" if language in {"zh", "ja", "th"} else r"[ \t]+"
    bridge = r"(?:" + gap + r"(?:" + bridge + r"))?" if bridge else ""
    identifier_prefix = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(cues) +
                                   r")" + bridge + r"[ \t:：#=—–\"'「]*$", re.IGNORECASE)

    def overlaps(start, end):
        return any(start < b and end > a for a, b, _ in spans)

    def add(start, end, kind, render):
        if overlaps(start, end):
            return
        try:
            spoken = render()
        except (ImportError, ValueError, TypeError, NotImplementedError, OverflowError, KeyError) as exc:
            spoken = text[start:end]
            notes.append(f"notation:preserved:{kind}:{type(exc).__name__}:{text[start:end]}")
        else:
            notes.append(f"notation:{kind}:{text[start:end]}")
        spans.append((start, end, spoken))

    spans.extend((m.start(), m.end(), m.group()) for m in _PHONE_HINT.finditer(text))
    for match in _address_matches(text):
        spans.append((match.start(), match.end(), match.group()))
        notes.append(f"notation:protected_literal:{match.group()}")
    for start, end in lexical_spans:
        add(start, end, "dictionary_reading", lambda start=start, end=end: text[start:end])
    for abbreviation, reading in cfg.get("native_abbreviations", {}).get(language, {}).items():
        if language == "zh":
            lead = r"(?<![A-Za-z0-9_])" if abbreviation[0].isascii() else ""
            trail = r"(?![A-Za-z0-9_])" if abbreviation[-1].isascii() else ""
            pat = lead + re.escape(abbreviation) + trail
        else:
            pat = r"(?<!\w)" + re.escape(abbreviation) + r"(?!\w)"
        for match in re.finditer(pat, text):
            add(match.start(), match.end(), "native_abbreviation", lambda value=reading: value)
    code_prefixes = cfg.get("technical_code_prefixes", {}).get(language, [])
    if code_prefixes:
        prefix = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, code_prefixes)) +
                            r")" + bridge + r"[ \t:：=]*$", re.I)
        for match in _NUMBER.finditer(text):
            if re.fullmatch(r"\d{3}", match.group()) and prefix.search(text[max(0, match.start()-64):match.start()]):
                add(match.start(), match.end(), "technical_code",
                    lambda value=match.group(): _digits(value, language, cfg))
    count_nouns = cfg.get("integer_count_nouns", {}).get(language, [])
    if count_nouns:
        following = re.compile(r"[ \t]+(?:" + "|".join(map(re.escape, count_nouns)) + r")(?!\w)", re.I)
        for match in _INTEGER_COUNT.finditer(text):
            if (following.match(text[match.end():]) and
                    not identifier_prefix.search(text[max(0, match.start()-64):match.start()])):
                def count(m=match):
                    value = re.sub(r"[.,]", "", m["n"])
                    spoken = _number(value, language, cfg)
                    if language == "es" and abs(int(value)) >= 10**6 and int(value) % 10**6 == 0:
                        spoken += " de"
                    return spoken
                add(match.start(), match.end(), "integer_count", count)
    # Keep the programming-language name available for the pronunciation
    # dictionary; its plus signs are not mathematical operators.
    for match in re.finditer(r"(?<![A-Za-z0-9_])C\+\+(?![A-Za-z0-9_+])", text):
        add(match.start(), match.end(), "programming_language", lambda m=match: m.group())
    if language == "en":
        for match in _EN_MONEY.finditer(text):
            def money(m=match):
                if m["left"] and m["right"]:
                    raise ValueError("ambiguous currency sign")
                sign = m["left"] or m["right"]
                word = "negative" if sign in {"-", "−"} else "positive"
                prefix = cfg["operator_words"]["en"][word] + " " if sign else ""
                if m["c"] == "£":
                    amount = Decimal(m["n"].replace(",", ""))
                    if amount * 100 != (amount * 100).to_integral_value():
                        return prefix + _number(m["n"], "en", cfg) + " pounds sterling"
                    words = _integer(amount, "en", to="currency", currency="GBP")
                    if amount == int(amount):
                        words = re.sub(r", zero pence\Z", "", words)
                    elif amount < 1:
                        words = re.sub(r"\Azero pounds sterling, ", "", words)
                    return prefix + words
                return prefix + m["c"] + m["n"]
            add(match.start(), match.end(), "english_currency", money)
        for match in _EN_HARDWARE.finditer(text):
            def hardware(m=match):
                suffix = "T I" if (m["suffix"] or "").lower() == "ti" else (m["suffix"] or "")
                return (m["family"].upper() + m["n"] + " " + suffix).strip()
            add(match.start(), match.end(), "english_hardware_model", hardware)
    elif language == "zh":
        for match in _EN_HARDWARE.finditer(text):
            def hardware(m=match):
                suffix = "T I" if (m["suffix"] or "").lower() == "ti" else (m["suffix"] or "")
                return (m["family"].upper() + " " + _digits(m["n"], "zh", cfg) + " " + suffix).strip()
            add(match.start(), match.end(), "chinese_hardware_model", hardware)
        # Chinese currency (e.g. ¥99, -¥50, +$29.99/月, ￥1,299.50/年) and ranges (¥50-100, $10-$20, 100-200元, 80%-90%, 10-20ms, 3-5天).
        _zh_cur = {"¥": "元", "￥": "元", "$": "美元", "€": "欧元", "£": "英镑"}
        _zh_period = {
            "小时": "小时", "分钟": "分钟", "季度": "季度", "千字": "千字", "万字": "万字",
            "百万": "百万", "公里": "公里", "千米": "千米", "千克": "千克", "公斤": "公斤",
            "平米": "平米", "平方米": "平方米", "立方米": "立方米", "词元": "词元",
            "月": "月", "年": "年", "天": "天", "日": "日", "周": "周", "季": "季",
            "时": "小时", "分": "分钟", "秒": "秒", "次": "次", "人": "人", "台": "台",
            "个": "个", "套": "套", "件": "件", "字": "字", "千": "千", "万": "万",
            "页": "页", "行": "行", "条": "条", "张": "张", "份": "份", "盒": "盒",
            "瓶": "瓶", "斤": "斤", "米": "米", "克": "克", "吨": "吨", "升": "升", "度": "度",
        }
        _zh_num_or_grouped = r"(?:" + _EN_GROUPED_NUM + "|" + _NUM + r")"
        _zh_per_pat = "|".join(re.escape(k) for k in sorted(_zh_period, key=len, reverse=True))
        # Unified Chinese numeric ranges BEFORE currency/math/ambiguous_fraction_or_identifier:
        # 1) Currency ranges: ¥50-100, ￥100~200, $10-$20
        for match in re.finditer(
            r"(?<![A-Za-z0-9_¥￥$€£])(?P<cur>[¥￥$€£])[ \t]*(?P<a>" + _zh_num_or_grouped +
            r")[ \t]*[-–—~～][ \t]*(?P=cur)?[ \t]*(?P<b>" + _zh_num_or_grouped + r")(?:[ \t]*(?P<mag>[万亿]))?(?![A-Za-z0-9_]|\.\d)",
            text,
        ):
            def zh_cur_range(m=match):
                a = _number(m["a"].replace(",", ""), "zh", cfg)
                b = _number(m["b"].replace(",", ""), "zh", cfg)
                return a + "到" + b + (m["mag"] or "") + _zh_cur[m["cur"]]
            add(match.start(), match.end(), "chinese_currency_range", zh_cur_range)
        # 2) Percentage ranges: 80%-90%, 10%~20%, 3.5%~5.2%
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.-])(?P<a>\d+(?:\.\d+)?)[%％]?[ \t]*[-–—~～][ \t]*(?P<b>\d+(?:\.\d+)?)[%％](?![A-Za-z0-9_])",
            text,
        ):
            if not has_explicit_math_context(text, match.start()):
                add(match.start(), match.end(), "chinese_percent_range",
                    lambda m=match: "百分之" + _number(m["a"], "zh", cfg) + "到百分之" + _number(m["b"], "zh", cfg))
        # 3) Unit / salary-K ranges: 10-20ms, 15-30ms, 8-16GB, 15k-25k, 30K~50K, 22℃~26℃
        _zh_range_unit_map = {
            "ms": "毫秒", "μs": "微秒", "ns": "纳秒", "s": "秒", "min": "分钟", "h": "小时", "hr": "小时",
            "GB": "G B", "MB": "M B", "KB": "K B", "TB": "T B", "GHz": "吉赫兹", "MHz": "兆赫兹", "kHz": "千赫兹", "Hz": "赫兹",
            "km/h": "千米每小时", "m/s": "米每秒", "km": "千米", "cm": "厘米", "mm": "毫米", "nm": "纳米",
            "kg": "千克", "mg": "毫克", "mAh": "毫安时", "dB": "分贝", "℃": "摄氏度", "°C": "摄氏度",
            "K": " K", "k": " K", "W": "瓦", "kW": "千瓦", "V": "伏", "mA": "毫安",
        }
        _zh_ru_pat = "|".join(re.escape(k) for k in sorted(_zh_range_unit_map, key=len, reverse=True))
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.-])(?P<a>\d+(?:\.\d+)?)(?P<ua>" + _zh_ru_pat + r")?[ \t]*[-–—~～][ \t]*(?P<b>\d+(?:\.\d+)?)[ \t]*(?P<ub>" + _zh_ru_pat + r")(?![A-Za-z0-9_/])",
            text,
        ):
            if has_explicit_math_context(text, match.start()):
                continue
            if Decimal(match["a"]) >= Decimal(match["b"]):
                continue
            def zh_unit_range(m=match):
                ua_s = _zh_range_unit_map[m["ua"]] if m["ua"] else ""
                ub_s = _zh_range_unit_map[m["ub"]]
                return _number(m["a"], "zh", cfg) + ua_s + "到" + _number(m["b"], "zh", cfg) + ub_s
            add(match.start(), match.end(), "chinese_unit_range", zh_unit_range)
        # 4) Plain Chinese measure/money/year ranges: 3-5 天, 100-200元, 2024-2026年, 第3-5章
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.-])(?P<a>\d+(?:\.\d+)?)[ \t]*[-–—~～][ \t]*(?P<b>\d+(?:\.\d+)?)[ \t]*(?P<u>元|万元|亿元|美元|欧元|天|周|月|年|小时|分钟|秒|倍|个|项|名|人|条|次|台|套|件|章|页|行|层|楼|档|级|岁|米|公里|千米)(?![A-Za-z0-9_])",
            text,
        ):
            if has_explicit_math_context(text, match.start()) or Decimal(match["a"]) >= Decimal(match["b"]):
                continue
            def zh_plain_range(m=match):
                if m["u"] == "年" and len(m["a"]) == 4 and len(m["b"]) == 4:
                    return _digits(m["a"], "zh", cfg) + "到" + _digits(m["b"], "zh", cfg) + "年"
                return _number(m["a"], "zh", cfg) + "到" + _number(m["b"], "zh", cfg) + m["u"]
            add(match.start(), match.end(), "chinese_plain_range", zh_plain_range)
        # 4b) Unitless numeric ranges with explicit range cue (e.g. "pH 稳定在 7.2-7.6", "范围 0.5-0.8")
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.\-])(?P<a>\d+(?:\.\d+)?)[ \t]*[-–—~～][ \t]*(?P<b>\d+(?:\.\d+)?)(?![A-Za-z0-9_.\-])",
            text,
        ):
            if has_explicit_math_context(text, match.start()) or Decimal(match["a"]) >= Decimal(match["b"]):
                continue
            prefix_r = text[max(0, match.start() - 20):match.start()]
            if re.search(r"(?:在|介于|范围|区间|保持|稳定|控制|波动|位于|处于|约|约在)[ \t:：为是]*$", prefix_r):
                add(match.start(), match.end(), "chinese_bare_range",
                    lambda m=match: _number(m["a"], "zh", cfg) + "到" + _number(m["b"], "zh", cfg))
        # 5) Chinese "+" count suffix: 500+, 100+, 25,000+, 50万+, 10w+, 99+ (never math like 2+3)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.,])(?P<n>" + _zh_num_or_grouped + r")(?P<mag>[wW万亿千])?\+(?![A-Za-z0-9_+\d])",
            text,
        ):
            if has_explicit_math_context(text, match.start()):
                continue
            def zh_plus_count(m=match):
                mag = "万" if (m["mag"] or "").lower() == "w" else (m["mag"] or "")
                return _number(m["n"].replace(",", ""), "zh", cfg) + mag + "加"
            add(match.start(), match.end(), "chinese_plus_count", zh_plus_count)
        # 6) Everyday Chinese codes / grades / telecom / rooms / bus routes / pickup codes / 7×24h
        for match in re.finditer(r"(?<![A-Za-z0-9_.])7[ \t]*[×*xX][ \t]*24[ \t]*[hH](?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_7x24h", lambda: "七乘二十四小时")
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<n>[1-9])(?P<tag>G-A|G|S(?=店)|[BC](?=[ \t]*(?:业务|产品|端|市场|客户|模式|场景|应用|软件|硬件|终端|平台|服务|生态|品牌))|A(?=[ \t]*(?:级|景区|旅游|大作|游戏|信用|评级|认证|写字楼|酒店)))(?![A-Za-z0-9_])",
            text,
        ):
            def zh_grade_net(m=match):
                tag = " ".join(m["tag"].replace("-", ""))
                return _number(m["n"], "zh", cfg) + " " + tag
            add(match.start(), match.end(), "chinese_grade_network", zh_grade_net)
        # Well-known Chinese digit-by-digit codes (996/618/315/985/211/12306/12345/110/119/120)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.\-])(?P<code>12306|12345|996(?=[ \t]*(?:工作制|加班|文化|模式))|618(?=[ \t]*(?:大促|购物|活动|狂欢))|315(?=[ \t]*(?:晚会|打假|曝光|消费))|(?:985|211)(?=[ \t]*(?:和|与|、|高校|大学|院校|本科|名校|毕业)))(?![A-Za-z0-9_.\-])",
            text,
        ):
            add(match.start(), match.end(), "chinese_cultural_code", lambda m=match: _digits(m["code"], "zh", cfg))
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<e>110|119|120)(?![A-Za-z0-9_.])", text):
            if re.search(r"(?:拨打|报警|火警|急救|电话|热线|打)", _context(text, match.start(), match.end())):
                add(match.start(), match.end(), "chinese_emergency_code", lambda m=match: _digits(m["e"], "zh", cfg))
        # Room numbers (1208室 -> 一二零八室) & bus routes (301路 -> 三零一路)
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<r>\d{3,4})(?=[ \t]*室)", text):
            add(match.start(), match.end(), "chinese_room_number", lambda m=match: _digits(m["r"], "zh", cfg))
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<b>\d{3,4})(?=[ \t]*路(?:[ \t]*公交|车))", text):
            add(match.start(), match.end(), "chinese_bus_route", lambda m=match: _digits(m["b"], "zh", cfg))
        # Hyphenated parcel pickup codes (取件码 8-2-3014 -> 八 二 三零一四)
        for match in re.finditer(r"(?<![A-Za-z0-9_-])(?P<p>\d{1,3}(?:-\d{1,6}){1,3})(?![A-Za-z0-9_-])", text):
            if re.search(r"(?:取件码|提货码|验证码|快递码|货架号)[ \t:：是为]*$", text[max(0, match.start() - 16):match.start()]):
                add(match.start(), match.end(), "chinese_pickup_code",
                    lambda m=match: " ".join(_digits(g, "zh", cfg) for g in m["p"].split("-")))
        # Consecutive HTTP/error status codes (HTTP 404 和 502 -> 四零四 / 五零二) and ports (端口 8080 和 3306 -> 八零八零 / 三三零六)
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<c1>[1-5]\d{2})(?:[ \t]*(?P<sep>和|与|、|或|及)[ \t]*(?P<c2>[1-5]\d{2}))?(?![A-Za-z0-9_.])", text):
            if re.search(r"(?:HTTP|状态码|错误码|故障码|返回码|响应码)[ \t:：]*$", text[max(0, match.start() - 20):match.start()], re.I):
                add(match.start("c1"), match.end("c1"), "chinese_status_code", lambda m=match: _digits(m["c1"], "zh", cfg))
                if match["c2"]:
                    add(match.start("c2"), match.end("c2"), "chinese_status_code", lambda m=match: _digits(m["c2"], "zh", cfg))
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<p1>\d{2,5})(?:[ \t]*(?:和|与|、|或|及)[ \t]*(?P<p2>\d{2,5}))+(?![A-Za-z0-9_.])", text):
            if re.search(r"(?:端口(?:号)?)[ \t:：是为]*$", text[max(0, match.start() - 16):match.start()]):
                for pm in re.finditer(r"\d{2,5}", match.group()):
                    add(match.start() + pm.start(), match.start() + pm.end(), "chinese_port_list",
                        lambda v=pm.group(): _digits(v, "zh", cfg))
        # Prefixed foreign currencies in zh (HK$56.80, JP¥15,800, NT$32,900, US$199, AU$80, CA$50, SG$120, RMB¥99) BEFORE bare $/¥!
        _zh_prefixed_cur = {
            "HK$": "港元", "US$": "美元", "NT$": "新台币", "AU$": "澳元",
            "CA$": "加元", "SG$": "新加坡元", "JP¥": "日元", "JP￥": "日元",
            "RMB¥": "元", "RMB￥": "元", "CN¥": "元", "CN￥": "元",
        }
        _zh_pcur_pat = "|".join(re.escape(k) for k in sorted(_zh_prefixed_cur, key=len, reverse=True))
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<lsign>[+\-−]?)(?P<pcur>" + _zh_pcur_pat + r")[ \t]*(?P<rsign>[+\-−]?)(?P<n>" + _zh_num_or_grouped +
            r")(?:[ \t]*(?P<mag>[万亿]))?(?:[ \t]*/[ \t]*(?P<per>" + _zh_per_pat + r"))?(?![A-Za-z0-9_]|\.\d)",
            text,
        ):
            if match["lsign"] and match["rsign"]:
                continue
            def zh_pcurrency(m=match):
                sign = m["lsign"] or m["rsign"]
                prefix = ("负" if sign in ("-", "−") else "正") if sign else ""
                n_clean = m["n"].replace(",", "")
                if "." in n_clean:
                    n_clean = n_clean.rstrip("0").rstrip(".")
                out = prefix + _number(n_clean, "zh", cfg) + (m["mag"] or "") + _zh_prefixed_cur[m["pcur"]]
                if m["per"]:
                    out += "每" + _zh_period[m["per"]]
                return out
            add(match.start(), match.end(), "chinese_prefixed_currency", zh_pcurrency)
        # Chinese stock ticker codes (06682.HK -> 零六六八二 点 H K, 600519.SH -> 六零零五一九 点 S H)
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<code>\d{5,6})\.(?P<mkt>HK|SH|SZ|BJ)(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_stock_ticker",
                lambda m=match: _digits(m["code"], "zh", cfg) + " 点 " + " ".join(m["mkt"]))
        # Chinese official document year brackets (国发〔2025〕18号 -> 二零二五) & ICP/filing numbers (京ICP备2024001234号-1)
        for match in re.finditer(r"〔(?P<yr>(?:19|20)\d{2})〕", text):
            add(match.start(), match.end(), "chinese_doc_year", lambda m=match: _digits(m["yr"], "zh", cfg) + " ")
        for match in re.finditer(r"(?P<pfx>ICP备|网安备|公网安备)[ \t]*(?P<id>\d{6,16})号(?:-(?P<subid>\d{1,3}))?", text):
            def zh_icp(m=match):
                out = m["pfx"] + " " + _digits(m["id"], "zh", cfg) + "号"
                if m["subid"]:
                    out += "杠" + _digits(m["subid"], "zh", cfg)
                return out
            add(match.start(), match.end(), "chinese_filing_number", zh_icp)
        # Chinese national/international standard codes (GB/T 22239-2019, ISO/IEC 27001:2022)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<std>GB/T|YD/T|SJ/T|QC/T|GA/T|JR/T|GB|ISO/IEC|ISO|IEC|IEEE)[ \t]+(?P<num>\d{3,6})(?:(?P<sep>[-:])(?P<yr>(?:19|20)\d{2}))?(?![A-Za-z0-9_])",
            text,
        ):
            def zh_std(m=match):
                std_raw = m["std"]
                std_s = " ".join(std_raw.replace("/", "")) if "/" in std_raw and std_raw != "ISO/IEC" else std_raw
                out = std_s + " " + _digits(m["num"], "zh", cfg)
                if m["yr"]:
                    out += (" 杠 " if m["sep"] == "-" else " ") + _digits(m["yr"], "zh", cfg)
                return out
            add(match.start(), match.end(), "chinese_standard_code", zh_std)
        # Year suffix ":2022" right after a lexical-protected standard number (e.g. ISO/IEC 27001:2022)
        for match in re.finditer(r"(?<=\d{4}):(?P<yr>(?:19|20)\d{2})(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_standard_year", lambda m=match: " " + _digits(m["yr"], "zh", cfg))
        # Mechanical engineering specs in zh: diameter Φ25mm, metric bolt M6×20, fillet radius 圆角 R15
        for match in re.finditer(r"[Φφ][ \t]*(?P<n>\d+(?:\.\d+)?)[ \t]*(?P<u>mm|cm|m|μm|in)(?![A-Za-z0-9_/])", text):
            add(match.start(), match.end(), "chinese_diameter",
                lambda m=match: "直径" + _quantity(m["n"], m["u"], "zh", cfg))
        for match in re.finditer(r"(?<![A-Za-z0-9_])M(?P<d>\d{1,2})[×x*](?P<l>\d{1,3})(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_metric_bolt",
                lambda m=match: f"M {_number(m['d'], 'zh', cfg)}乘{_number(m['l'], 'zh', cfg)}")
        for match in re.finditer(r"(?<![A-Za-z0-9_])R(?P<r>\d+(?:\.\d+)?)(?![A-Za-z0-9_])", text):
            if re.search(r"(?:圆角|半径|倒角|曲率)[ \t]*$", text[max(0, match.start() - 10):match.start()]):
                add(match.start(), match.end(), "chinese_fillet_radius",
                    lambda m=match: "R " + _number(m["r"], "zh", cfg))
        # Finance FX pairs (USD/CNY, EUR/USD) & financial ratio pairs (LTV/CAC, P/E, P/B, EV/EBITDA) in zh
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<a>USD|CNY|RMB|EUR|GBP|JPY|HKD|AUD|CAD|CHF|SGD)/(?P<b>USD|CNY|RMB|EUR|GBP|JPY|HKD|AUD|CAD|CHF|SGD)(?![A-Za-z0-9_])",
            text,
        ):
            add(match.start(), match.end(), "chinese_fx_pair",
                lambda m=match: f"{' '.join(m['a'])} 兑 {' '.join(m['b'])}")
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<a>LTV|EV|P|D|S|C)/(?P<b>CAC|EBITDA|E|B|S|N)(?![A-Za-z0-9_])",
            text,
        ):
            add(match.start(), match.end(), "chinese_fin_ratio",
                lambda m=match: f"{m['a']} 比 {m['b']}")
        for match in re.finditer(
            r"(?<![A-Za-z0-9_¥￥$€£+\-−])(?P<lsign>[+\-−]?)(?P<cur>[¥￥$€£])[ \t]*(?P<rsign>[+\-−]?)(?P<n>" + _zh_num_or_grouped +
            r")(?:[ \t]*(?P<mag>[万亿]))?(?:[ \t]*/[ \t]*(?P<per>" + _zh_per_pat + r"))?(?![A-Za-z0-9_]|\.\d)",
            text,
        ):
            if match["lsign"] and match["rsign"]:
                continue
            def zh_currency(m=match):
                sign = m["lsign"] or m["rsign"]
                prefix = ("负" if sign in ("-", "−") else "正") if sign else ""
                n_clean = m["n"].replace(",", "")
                # Drop trailing .00 on currency amounts like 1,299.50 -> 1299.5 or 100.00 -> 100
                if "." in n_clean:
                    n_clean = n_clean.rstrip("0").rstrip(".")
                out = prefix + _number(n_clean, "zh", cfg) + (m["mag"] or "") + _zh_cur[m["cur"]]
                if m["per"]:
                    out += "每" + _zh_period[m["per"]]
                return out
            add(match.start(), match.end(), "chinese_currency", zh_currency)
        # V4-ported NO.001 / No.12 numbered identifiers in zh
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?:NO|No)\.(?P<n>\d+)(?![A-Za-z0-9_]|\.\d)", text):
            add(match.start(), match.end(), "chinese_numbered_id",
                lambda m=match: "N O " + _digits(m["n"], "zh", cfg))
        # V4-ported 尾号 / 末四位 / 后四位 + optional contrast ("尾号 5690，不是 4090")
        _zh_contrast_re = re.compile(
            r"[ \t]*(?:[,，][ \t]*)?(?:不是|而不是|而非)[ \t]*(?P<alt>\d+)(?![A-Za-z0-9_]|[.,]\d)"
        )
        for match in re.finditer(
            r"(?:尾号|(?:最后|末|后)[ \t]*(?:四|4)[ \t]*位)[ \t]*(?:是|为)?[ \t]*[:：]?[ \t]*(?P<val>\d{2,8})(?![A-Za-z0-9_]|[.,]\d)",
            text,
        ):
            add(match.start("val"), match.end("val"), "chinese_tail_digits",
                lambda m=match: _digits(m["val"], "zh", cfg))
            alt_m = _zh_contrast_re.match(text, match.end("val"))
            if alt_m and len(alt_m["alt"]) == len(match["val"]):
                add(alt_m.start("alt"), alt_m.end("alt"), "chinese_tail_contrast",
                    lambda am=alt_m: _digits(am["alt"], "zh", cfg))
        # V4-ported English ordinals inside Chinese (1st, 2nd, 3rd, 4th -> 第一/第二/第三/第四)
        for match in re.finditer(r"(?<![A-Za-z0-9_./+\-])(?P<n>\d+)(?P<suf>st|nd|rd|th)(?![A-Za-z0-9_])", text, re.I):
            n_val = int(match["n"])
            exp_suf = "th" if 10 <= n_val % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n_val % 10, "th")
            if match["suf"].lower() == exp_suf:
                add(match.start(), match.end(), "chinese_ordinal",
                    lambda v=match["n"]: "第" + _number(v, "zh", cfg))
        # V4-ported lowercase ML/signal symbol labels before comparison operators (lr=0.001, snr>=28dB)
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<lbl>lr|snr)(?=[ \t]*(?:>=|<=|!=|[=<>≤≥≠]))", text, re.I):
            add(match.start(), match.end(), "chinese_symbol_label",
                lambda m=match: " ".join(m["lbl"].upper()))
        # V4-ported I/O, A/B, 24/7 guards before math/fraction
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<tok>I/O|A/B)(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_slash_acronym",
                lambda m=match: m["tok"].replace("/", " "))
        for match in re.finditer(r"(?<![A-Za-z0-9_])24/7(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_24_7", lambda: "二十四乘七")
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<n>" + _zh_num_or_grouped + r")(?P<mag>[万亿])?[ \t]*(?P<unit>元|美元|欧元|英镑|次|帧|条|笔|张|份|人|台|度|升|吨|千克|克)[ \t]*/[ \t]*(?P<per>" + _zh_per_pat + r")(?![A-Za-z0-9_])",
            text,
        ):
            def zh_rate(m=match):
                return _number(m["n"].replace(",", ""), "zh", cfg) + (m["mag"] or "") + m["unit"] + "每" + _zh_period[m["per"]]
            add(match.start(), match.end(), "chinese_slash_rate", zh_rate)
        # Percentage/permille per period rate in zh (0.5‰/天 -> 千分之零点五每天, 5%/年 -> 百分之五每年)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.\-−])(?P<n>\d+(?:\.\d+)?)[ \t]*(?P<sym>[%％‰])[ \t]*/[ \t]*(?P<per>" + _zh_per_pat + r")(?![A-Za-z0-9_])",
            text,
        ):
            def zh_pct_rate(m=match):
                pre = "千分之" if m["sym"] == "‰" else "百分之"
                return pre + _number(m["n"], "zh", cfg) + "每" + _zh_period[m["per"]]
            add(match.start(), match.end(), "chinese_pct_per_period", zh_pct_rate)
        # Chinese scientific notation with Unicode superscript + optional unit (e.g. 3×10⁸ m/s, 10⁻⁶).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?:(?P<coef>" + _NUM + r")[ \t]*[×*][ \t]*)?10(?P<sup>[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)"
            r"(?:[ \t]*(?P<u>m/s²|m/s|km/s|km/h|J/K|kJ/K|J/mol|W/m²|N·m|kW·h|kWh|GHz|MHz|kHz|Hz|ms|μs|ns|km|cm|mm|nm|μm|m|kg|mg|g|s|kW|MW|GW|W|kJ|J|kPa|Pa|N))?(?![A-Za-z0-9_/])",
            text,
        ):
            def zh_sci_sup(m=match):
                exp_raw = m["sup"].translate(_SUPERSCRIPT_MAP)
                exp_spoken = _number(exp_raw, "zh", cfg)
                base = _power("十", exp_spoken, "zh", cfg)
                out = (_number(m["coef"], "zh", cfg) + "乘以" + base) if m["coef"] else base
                if m["u"]:
                    u = cfg["unit_symbol_aliases"].get(m["u"], m["u"])
                    if u in cfg["units"] and "zh" in cfg["units"][u]:
                        out += _unit_form(cfg["units"][u]["zh"], "2", "zh")
                    else:
                        out += " " + m["u"]
                return out
            add(match.start(), match.end(), "chinese_sci_superscript", zh_sci_sup)
        # Chinese video/display resolution + optional @fps/@Hz (e.g. 4K@60fps, 1080p@30fps, 4K, 1080p).
        # Strictly requires no leading dot (guards 2.2kΩ) and uppercase K for 2K/4K/8K!
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<res>(?:2|4|8)K|(?:480|720|1080|1440|2160)[pPiI])"
            r"(?:[ \t]*@[ \t]*(?P<rate>\d+(?:\.\d+)?)[ \t]*(?P<ru>fps|FPS|Hz|hz))?(?![A-Za-z0-9_Ωμµ°])",
            text,
        ):
            def zh_av_res(m=match):
                res = m["res"]
                num_part, suf = res[:-1], res[-1].upper()
                res_spoken = (_digits(num_part, "zh", cfg) if len(num_part) >= 3 else _number(num_part, "zh", cfg)) + " " + suf
                if m["rate"]:
                    ru_key = "fps" if m["ru"].lower() == "fps" else "Hz"
                    rate_spoken = _quantity(m["rate"], ru_key, "zh", cfg)
                    return res_spoken + " " + rate_spoken
                return res_spoken
            add(match.start(), match.end(), "chinese_av_resolution", zh_av_res)
        # Short K count / context-window / color-temp suffix (128K, 5000K) & LLM parameter B suffix (35B, 1.7B, 4B) in zh.
        # Runs right after chinese_av_resolution (2K/4K/8K) and BEFORE _FORMULA_LIKE so "128K + 实时调用" isn't eaten by math!
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.+\-])(?P<n>\d+(?:\.\d+)?)[ \t]*(?P<u>[kK]|B)(?![A-Za-z0-9_Ωμµ°]|/[a-z])",
            text,
        ):
            prefix = text[max(0, match.start() - 24):match.start()]
            near_ctx = text[max(0, match.start() - 4):min(len(text), match.end() + 4)]
            if re.search(r"[=<>≤≥≠≈^²³√]", near_ctx) or identifier_prefix.search(prefix):
                continue
            add(match.start(), match.end(), "chinese_k_b_suffix",
                lambda m=match: _number(m["n"], "zh", cfg) + " " + m["u"].upper())
        # International phone country codes before phone/mobile numbers (+86 138-0013-8000 -> 加八六 ...)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])\+(?P<cc>86|852|853|886|1|44|49|33|81|82)(?=[ \t-]+(?:1[3-9]\d|\d{2,4}[- ]\d{3,4}))",
            text,
        ):
            add(match.start(), match.end(), "chinese_phone_cc",
                lambda m=match: "加" + _digits(m["cc"], "zh", cfg))
        # Chinese hotline & landline telephone numbers (e.g. 400-800-1234, 800-820-8820, 010-12345678).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_-])(?P<p1>(?:400|800)-?\d{3,4}-\d{3,4}|0\d{2,3}-\d{7,8})(?![A-Za-z0-9_-])",
            text,
        ):
            def zh_hotline(m=match):
                return " ".join(_digits(g, "zh", cfg) for g in m["p1"].split("-") if g)
            add(match.start(), match.end(), "chinese_hotline", zh_hotline)
        # Chinese ratios (e.g. 宽高比 16:9, 长宽比 16:9:1, 比例尺 1:50000) before _CLOCK so 16:9 isn't misread as clock/raw.
        for match in re.finditer(r"(?<![A-Za-z0-9_:])(?P<parts>\d{1,7}(?::\d{1,7}){1,3})(?![A-Za-z0-9_:])", text):
            parts = match["parts"].split(":")
            left_clause = re.split(r"[，,。；;！？!\n]", text[:match.start()])[-1][-20:]
            right_clause = re.split(r"[，,。；;！？!\n]", text[match.end():], maxsplit=1)[0][:12]
            clause_ctx = left_clause + " " + right_clause
            is_std_aspect = len(parts) == 2 and (parts[0], parts[1]) in {
                ("16", "9"), ("9", "16"), ("4", "3"), ("3", "4"), ("21", "9"),
                ("16", "10"), ("3", "2"), ("2", "3"), ("1", "1"), ("32", "9"),
            }
            has_ratio_cue = bool(re.search(r"宽高比|长宽比|屏幕比|画幅|比例尺|比例|缩放|配比|比率|比值|对比|比分|胜负|纵横比", clause_ctx))
            has_clock_cue = bool(re.search(r"时间|开放|午休|值守|点|分|秒|上午|下午|晚上|凌晨|录音|时间戳|时长|耗时", clause_ctx))
            if (has_ratio_cue or is_std_aspect) and not (has_clock_cue and not has_ratio_cue):
                add(match.start(), match.end(), "chinese_ratio",
                    lambda ps=parts: "比".join(_number(p, "zh", cfg) for p in ps))
        # Binary & hex literals in zh (0b1010 -> 零 B 一零一零, 0x1A2B -> 零 X 一 A 二 B, never English "one"/"ten"!)
        for match in re.finditer(r"(?<![A-Za-z0-9_])0[bB](?P<bits>[01]{2,32})(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_binary_literal",
                lambda m=match: "零 B " + _digits(m["bits"], "zh", cfg))
        for match in re.finditer(r"(?<![A-Za-z0-9_])0[xX](?P<hex>[0-9A-Fa-f]{1,16})(?![A-Za-z0-9_])", text):
            def zh_hex_lit(m=match):
                return "零 X " + " ".join(
                    _digits(c, "zh", cfg) if c.isdigit() else c.upper()
                    for c in m["hex"]
                )
            add(match.start(), match.end(), "chinese_hex_literal", zh_hex_lit)
        # Nuclear isotopes in zh BEFORE chem/math (¹⁴C -> 碳十四, ²³⁵U -> 铀二三五, ²H -> 氢二, ⁴He -> 氦四)
        _zh_isotope_el = {
            "C": "碳", "U": "铀", "H": "氢", "He": "氦", "O": "氧", "N": "氮", "Pu": "钚",
            "Co": "钴", "I": "碘", "Cs": "铯", "Sr": "锶", "Ra": "镭", "Th": "钍", "Rn": "氡",
            "K": "钾", "Na": "钠", "Fe": "铁", "P": "磷", "S": "硫", "Cl": "氯", "Ar": "氩",
            "Ca": "钙", "Li": "锂", "Be": "铍", "B": "硼", "F": "氟", "Ne": "氖", "Al": "铝",
            "Si": "硅", "Pb": "铅", "Bi": "铋", "Po": "钋", "Tc": "锝", "Am": "镅", "Cf": "锎",
        }
        for match in re.finditer(
            r"(?<![A-Za-z0-9_⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻])(?P<mass>[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3})(?P<el>[A-Z][a-z]?)(?![A-Za-z0-9_])",
            text,
        ):
            def zh_isotope(m=match):
                mass_d = m["mass"].translate(_SUPERSCRIPT_MAP)
                mass_s = _digits(mass_d, "zh", cfg) if len(mass_d) >= 3 else _number(mass_d, "zh", cfg)
                el_s = _zh_isotope_el.get(m["el"], " ".join(m["el"].upper()) + " ")
                return f"{el_s}{mass_s}"
            add(match.start(), match.end(), "chinese_isotope", zh_isotope)
        # Chemical ions & oxidation states BEFORE chem/sup rules (Fe²⁺ -> F E 二正, SO₄²⁻ -> S O 四 二负, OH⁻ -> O H 负, NH₄⁺ -> N H 四 正; never hijack matrix inverse A⁻¹!)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<base>(?:[A-Z][a-z]?[₀-₉]*)+)(?P<num>[²³⁴⁵⁶⁷⁸⁹]?)(?P<sgn>[⁺⁻])(?![A-Za-z0-9_⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹])",
            text,
        ):
            def zh_chem_ion(m=match):
                out = []
                for tok in re.findall(r"[A-Z][a-z]?|[₀-₉]+", m["base"]):
                    if tok[0] in "₀₁₂₃₄₅₆₇₈₉":
                        out.append(_number(tok.translate(_SUBSCRIPT_MAP), "zh", cfg))
                    else:
                        out.append(" ".join(tok.upper()))
                chg = (_number(m["num"].translate(_SUPERSCRIPT_MAP), "zh", cfg) if m["num"] else "") + ("正" if m["sgn"] == "⁺" else "负")
                out.append(chg)
                return " ".join(out)
            add(match.start(), match.end(), "chinese_chem_ion", zh_chem_ion)
        # Stoichiometric & subscripted chemical formulas BEFORE _FORMULA_LIKE (4NH₃, 5O₂, 6H₂O, 2H₂O₂, Na₂SO₄, 2NaOH)
        # Guard: single-element subscripts like R₁/R₂/V₁/T₁/F₁/P₁ stay free for physics/circuit equations!
        _has_chem_eq = bool(re.search(r"[A-Z][a-z]?[₀-₉]", text))
        _zh_diatomic = {"H", "O", "N", "F", "Cl", "Br", "I", "S", "P"}
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<coef>\d+)?(?P<chem>(?:[A-Z][a-z]?[₀-₉]*)+)(?![A-Za-z0-9_₀-₉⁺⁻])",
            text,
        ):
            chem = match["chem"]
            has_sub = any(c in "₀₁₂₃₄₅₆₇₈₉" for c in chem)
            elems = re.findall(r"[A-Z][a-z]?", chem)
            if len(elems) == 1 and not (has_sub and elems[0] in _zh_diatomic and (match["coef"] or not chem.endswith("₁"))):
                continue
            # Match if it has a chemical subscript (e.g. 4NH₃, 2H₂O₂, Na₂SO₄), OR a stoichiometric coeff + element pair in a chemical-equation sentence (e.g. 4NO, 2NaOH)
            if not has_sub and not (match["coef"] and _has_chem_eq and len(chem) >= 2 and re.fullmatch(r"(?:[A-Z][a-z]?){2,4}", chem) and chem not in {"GB", "MB", "KB", "TB", "PB", "Hz", "Pa", "Wh", "Ah", "Bq", "Gy", "Sv", "Wb", "Gs", "kW", "MW", "GW", "TW", "mW", "kV", "mV", "kA", "mA", "kJ", "MJ", "kN", "MN", "km", "cm", "mm", "nm", "kg", "mg", "ms", "ns", "dB", "px", "kt"}):
                continue
            def zh_chem_formula(m=match):
                out = []
                if m["coef"]:
                    out.append(_number(m["coef"], "zh", cfg))
                for tok in re.findall(r"[A-Z][a-z]?|[₀-₉]+", m["chem"]):
                    if tok[0] in "₀₁₂₃₄₅₆₇₈₉":
                        out.append(_number(tok.translate(_SUBSCRIPT_MAP), "zh", cfg))
                    else:
                        out.append(" ".join(tok.upper()))
                return " ".join(out)
            add(match.start(), match.end(), "chinese_chem_formula", zh_chem_formula)
        # Financial valuation multiples in zh (PE = 22.8x -> P E 等于 二十二点八倍, 市盈率 18.5x -> 市盈率 十八点五倍)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<metric>PE|PB|PS|PCF|市盈率|市净率|市销率)[ \t]*(?P<op>=|约|为|达|至|到)?[ \t]*(?P<n>\d+(?:\.\d+)?)[xX](?![A-Za-z0-9_])",
            text,
        ):
            def zh_val_mult(m=match):
                m_s = " ".join(m["metric"]) if m["metric"].isascii() else m["metric"]
                op_s = " 等于 " if m["op"] == "=" else (m["op"] or " ")
                return f"{m_s}{op_s}{_number(m['n'], 'zh', cfg)}倍"
            add(match.start(), match.end(), "chinese_valuation_multiple", zh_val_mult)
        # Chinese simple fractions with fraction cue (e.g. 进度完成 3/4, 占比 2/3).
        for match in re.finditer(r"(?<![A-Za-z0-9_./])(?P<a>[1-9]\d?)/(?P<b>[1-9]\d{0,2})(?![A-Za-z0-9_./])", text):
            a_val, b_val = int(match["a"]), int(match["b"])
            prefix = text[max(0, match.start() - 24):match.start()]
            suffix = text[match.end():match.end() + 12]
            if (a_val < b_val <= 100
                    and re.search(r"(?:占比|占|完成|进度|超过|超|不足|低于|高于|约|大约|达到|近|提升(?:至|到)?|提高(?:至|到)?|下降|减少|增加|淘汰|约占|原来的|原有的|节省|节约|压缩至|缩减|降至|降到|缩小至|扩大到|缩短|降低|突破|接近|高达|仅为|仅占)[ \t]*$", prefix)
                    and not _ZH_DATE_CUE.search(prefix)
                    and not re.match(r"[ \t]*(?:mmHg|kPa|月|日)", suffix)):
                add(match.start(), match.end(), "chinese_fraction",
                    lambda a=a_val, b=b_val: _integer(b, "zh") + "分之" + _integer(a, "zh"))
        # Chinese fiscal years, quarters, and half-years (e.g. FY2026, Q4, H1 2026).
        for match in re.finditer(r"(?<![A-Za-z0-9_])FY[ \t]*(?P<y>(?:19|20)\d{2})(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_fiscal_year",
                lambda m=match: "F Y " + _digits(m["y"], "zh", cfg))
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<p>Q[1-4]|H[12])[ \t]+(?P<y>(?:19|20)\d{2})(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_quarter_year",
                lambda m=match: m["p"][0] + " " + _number(m["p"][1], "zh", cfg) + " " + _digits(m["y"], "zh", cfg))
        for match in re.finditer(r"(?<![A-Za-z0-9_])Q(?P<q1>[1-4])[ \t]*[-–—~～][ \t]*Q(?P<q2>[1-4])(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_quarter_range",
                lambda m=match: f"Q {_number(m['q1'], 'zh', cfg)} 到 Q {_number(m['q2'], 'zh', cfg)}")
        # Chinese fiscal quarter/half (2026Q3 / 2026 Q3 -> 二零二六年第三季度, 2026H1 -> 二零二六年上半年).
        # Must precede bare chinese_quarter (Q[1-4]) so spaced "2026 Q1" isn't shadowed by "Q1".
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<y>(?:19|20)\d{2})[ \t]*(?P<p>Q[1-4]|H[12])(?![A-Za-z0-9_])", text):
            def zh_fiscal(m=match):
                ys = _digits(m["y"], "zh", cfg) + "年"
                p = m["p"]
                if p.startswith("Q"):
                    return ys + f"第{_number(p[1], 'zh', cfg)}季度"
                return ys + ("上半年" if p == "H1" else "下半年")
            add(match.start(), match.end(), "chinese_fiscal_period", zh_fiscal)
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<k>Q)(?P<n>[1-4])(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_quarter",
                lambda m=match: "Q " + _number(m["n"], "zh", cfg))
        # Chinese expressway / train / terminal codes (e.g. G2 京沪高速, G15, D123 次, T3 航站楼).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<pfx>[GSDKTZCY])(?P<num>[1-9]\d{0,3})(?=[ \t]*(?:高速|国道|省道|京|沪|广|深|成|渝|杭|宁|次|列车|高铁|动车|航站楼|展馆|展厅))",
            text,
        ):
            def zh_route_code(m=match):
                n_str = m["num"]
                spoken_n = _digits(n_str, "zh", cfg) if len(n_str) >= 3 else _number(n_str, "zh", cfg)
                return m["pfx"] + " " + spoken_n
            add(match.start(), match.end(), "chinese_route_code", zh_route_code)
        # Chinese license plate (e.g. 苏E·55M08, 京A88888).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<prov>[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼])"
            r"(?P<city>[A-Z])[·•.\- ]?(?P<plate>[A-Z0-9]{5,6})(?![A-Za-z0-9])",
            text,
        ):
            if sum(ch.isdigit() for ch in match["plate"]) >= 2:
                def zh_plate(m=match):
                    chars = [_digits(ch, "zh", cfg) if ch.isdigit() else ch for ch in m["plate"]]
                    return m["prov"] + " " + m["city"] + " " + " ".join(chars)
                add(match.start(), match.end(), "chinese_license_plate", zh_plate)
        # Chinese blood pressure / dual reading with unit (e.g. 115/77 mmHg).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_./])(?P<a>\d{2,3})/(?P<b>\d{2,3})[ \t]*(?P<u>mmHg|kPa)(?![A-Za-z0-9_/])",
            text,
        ):
            def zh_bp(m=match):
                unit_zh = _unit_form(cfg["units"][m["u"]]["zh"], m["b"], "zh") if m["u"] in cfg["units"] else m["u"]
                return _number(m["a"], "zh", cfg) + "， " + _number(m["b"], "zh", cfg) + unit_zh
            add(match.start(), match.end(), "chinese_dual_measurement", zh_bp)
        # Chinese magnitude ranges (3万-5万元 -> 三万到五万元, 1.5亿-2亿元 -> 一点五亿到二亿元) BEFORE signed numbers!
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<n1>\d+(?:\.\d+)?)(?P<m1>[万亿千百])?[ \t]*[-–—~～][ \t]*(?P<n2>\d+(?:\.\d+)?)(?P<m2>[万亿千百])",
            text,
        ):
            add(match.start(), match.end(), "chinese_magnitude_range",
                lambda m=match: f"{_number(m['n1'], 'zh', cfg)}{m['m1'] or ''}到{_number(m['n2'], 'zh', cfg)}{m['m2']}")
        # Chinese hyphenated mobile numbers (138-0013-8000 -> 一三八 零零一三 八零零零).
        for match in re.finditer(r"(?<!\d)(?P<p1>1[3-9]\d)-(?P<p2>\d{4})-(?P<p3>\d{4})(?!\d)", text):
            add(match.start(), match.end(), "chinese_mobile_hyphen",
                lambda m=match: f"{_digits(m['p1'], 'zh', cfg)} {_digits(m['p2'], 'zh', cfg)} {_digits(m['p3'], 'zh', cfg)}")
        # Chinese natural fractions (2/3 的模型 -> 三分之二, 1/10 秒 -> 十分之一, 3/4 权重 -> 四分之三).
        for match in re.finditer(r"(?<![A-Za-z0-9_./])(?P<num>[1-9]\d?)/(?P<den>[1-9]\d?)(?![A-Za-z0-9_./])", text):
            num_i, den_i = int(match["num"]), int(match["den"])
            if num_i < den_i and re.match(
                r"[ \t]*(?:的|秒|分|小时|米|升|克|吨|场景|比例|占比|份额|以上|以下|左右|用户|模型|客户|企业|"
                r"样本|权重|参数|来自|已|完成|实现|达到|超过|不足|采用|使用|支持|覆盖|部署|数据|流量|算力|时间|成本|能耗|空间|内存|显存|带宽)",
                text[match.end():],
            ):
                if not _ZH_DATE_LABEL.search(text[max(0, match.start() - 24):match.start()]):
                    add(match.start(), match.end(), "chinese_fraction",
                        lambda n=match["num"], d=match["den"]: f"{_number(d, 'zh', cfg)}分之{_number(n, 'zh', cfg)}")
        # Chinese ordinal ranges (第1-5节 -> 第一到五节, 第6-10章 -> 第六到十章).
        for match in re.finditer(r"第(?P<a>\d+)[ \t]*[-–—~～][ \t]*(?P<b>\d+)(?P<unit>[章节条项款页行步阶段批轮次级类组名号])", text):
            add(match.start(), match.end(), "chinese_ordinal_range",
                lambda m=match: f"第{_number(m['a'], 'zh', cfg)}到{_number(m['b'], 'zh', cfg)}{m['unit']}")
        # Chinese figure/table/equation dashed numbers (表2-1 -> 表二杠一, 图3-2 -> 图三杠二, 式4-1 -> 式四杠一).
        for match in re.finditer(r"(?P<lbl>表|图|式|附录|附件|例)[ \t]*(?P<a>\d{1,3})-(?P<b>\d{1,3})(?![A-Za-z0-9_.\-])", text):
            add(match.start(), match.end(), "chinese_figure_table_num",
                lambda m=match: f"{m['lbl']}{_number(m['a'], 'zh', cfg)}杠{_number(m['b'], 'zh', cfg)}")
        # Chinese numeric-unit range using full units table (10-25Gbps -> 十到二十五吉比特每秒, 100-200GB -> 一百到二百G B).
        _zh_unit_names = sorted(
            [u for u in set(cfg["units"]) | set(cfg["unit_symbol_aliases"]) if len(u) >= 2 and u not in cfg.get("contextual_units", {}) and not u.startswith("元/")],
            key=len, reverse=True,
        )
        if _zh_unit_names:
            _zh_ur_re = re.compile(
                r"(?<![A-Za-z0-9_.\-])(?P<n1>\d+(?:\.\d+)?)[ \t]*[-–—~～][ \t]*(?P<n2>\d+(?:\.\d+)?)[ \t]*(?P<u>"
                + "|".join(re.escape(u) for u in _zh_unit_names)
                + r")(?![A-Za-z0-9_/])"
            )
            for match in _zh_ur_re.finditer(text):
                u_key = cfg["unit_symbol_aliases"].get(match["u"], match["u"])
                if u_key in cfg["units"] and "zh" in cfg["units"][u_key]:
                    u_zh = cfg["units"][u_key]["zh"][0]
                    add(match.start(), match.end(), "chinese_unit_range",
                        lambda m=match, uz=u_zh: f"{_number(m['n1'], 'zh', cfg)}到{_number(m['n2'], 'zh', cfg)}{uz}")
        # Chinese clock time range (e.g. 09:00-18:00, 12:00~13:30, 9:30-11:45).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_:])(?P<t1>\d{1,2}:\d{2}(?::\d{2})?)[ \t]*[-–—~～][ \t]*(?P<t2>\d{1,2}:\d{2}(?::\d{2})?)(?![A-Za-z0-9_:])",
            text,
        ):
            def zh_clock_range(m=match):
                return _clock(m["t1"], False, "zh", cfg) + "到" + _clock(m["t2"], False, "zh", cfg)
            add(match.start(), match.end(), "chinese_clock_range", zh_clock_range)
        # Chinese timezone offsets (UTC+8, GMT+08:00, UTC-5) BEFORE _CLOCK & signed_number!
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<tz>UTC|GMT)[ \t]*(?P<sign>[+\-−])[ \t]*(?P<h>\d{1,2})(?::(?P<m>\d{2}))?(?![A-Za-z0-9_:])",
            text,
        ):
            def zh_tz(m=match):
                tz_s = " ".join(m["tz"])
                sgn = "加" if m["sign"] == "+" else "减"
                hs = _number(str(int(m["h"])), "zh", cfg)
                if m["m"] and int(m["m"]) > 0:
                    return f"{tz_s} {sgn}{hs}小时{_number(str(int(m['m'])), 'zh', cfg)}分"
                return f"{tz_s} {sgn}{hs}"
            add(match.start(), match.end(), "chinese_timezone", zh_tz)
        # Chinese compound short durations (2h30m, 1h15m30s, 45m20s).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?:(?P<h>\d+)h(?P<m>\d+)m(?:(?P<s>\d+)s)?|(?P<m2>\d+)m(?P<s2>\d+)s)(?![A-Za-z0-9_])",
            text,
        ):
            def zh_comp_dur(m=match):
                if m["h"] is not None:
                    out = f"{_number(m['h'], 'zh', cfg)}小时{_number(m['m'], 'zh', cfg)}分"
                    if m["s"] is not None:
                        out += f"{_number(m['s'], 'zh', cfg)}秒"
                    return out
                return f"{_number(m['m2'], 'zh', cfg)}分{_number(m['s2'], 'zh', cfg)}秒"
            add(match.start(), match.end(), "chinese_compound_duration", zh_comp_dur)
        # Chinese DMS angle notation (30°15′45″ -> 三十度十五分四十五秒; 30°15′ -> 三十度十五分).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<d>\d+(?:\.\d+)?)°(?P<m>\d+(?:\.\d+)?)[′'](?:(?P<s>\d+(?:\.\d+)?)[″\"])?(?![0-9])",
            text,
        ):
            def zh_dms(m=match):
                out = f"{_number(m['d'], 'zh', cfg)}度{_number(m['m'], 'zh', cfg)}分"
                if m["s"] is not None:
                    out += f"{_number(m['s'], 'zh', cfg)}秒"
                return out
            add(match.start(), match.end(), "chinese_dms_angle", zh_dms)
        # Chinese date range with dash/tilde between Chinese date tokens (9月15日-9月20日, 3月-5月, 2025年-2026年).
        for match in re.finditer(
            r"(?P<d1>(?:(?:19|20)\d{2}年)?(?:\d{1,2}月(?:\d{1,2}[日号])?)|(?:19|20)\d{2}年)[ \t]*[-–—~～][ \t]*"
            r"(?P<d2>(?:(?:19|20)\d{2}年)?(?:\d{1,2}月(?:\d{1,2}[日号])?)|(?:19|20)\d{2}年|\d{1,2}[日号])",
            text,
        ):
            def zh_cn_date_range(m=match):
                def _cn_d(s):
                    s = re.sub(r"((?:19|20)\d{2})(?=年)", lambda ym: _digits(ym.group(1), "zh", cfg), s)
                    s = re.sub(r"\d+", lambda nm: _number(str(int(nm.group(0))), "zh", cfg), s)
                    return s
                return _cn_d(m["d1"]) + "到" + _cn_d(m["d2"])
            add(match.start(), match.end(), "chinese_cn_date_range", zh_cn_date_range)
        # Chinese year range before 学年/年度/年/届/赛季/财年 (2025-2026学年, 2025/2026学年 -> 二零二五到二零二六学年).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.\-])(?P<y1>(?:19|20)\d{2})[ \t]*[-–—~～/][ \t]*(?P<y2>(?:19|20)\d{2})(?=(?:学年|年度|年|届|赛季|财年))",
            text,
        ):
            add(match.start(), match.end(), "chinese_year_range",
                lambda m=match: _digits(m["y1"], "zh", cfg) + "到" + _digits(m["y2"], "zh", cfg))
        # Programming array slices in zh BEFORE _CLOCK (arr[0:10] -> arr 切片 零到十, tensor[:128] -> tensor 切片 到一百二十八)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<id>[A-Za-z_][A-Za-z0-9_]{0,15})\[(?P<a>\d*):(?P<b>\d*)(?::(?P<c>\d+))?\]",
            text,
        ):
            def zh_slice(m=match):
                a_s = _number(m["a"], "zh", cfg) if m["a"] else ""
                b_s = _number(m["b"], "zh", cfg) if m["b"] else "末尾"
                body = f"{a_s}到{b_s}" if a_s else f"到{b_s}"
                if m["c"]:
                    body += f"步长{_number(m['c'], 'zh', cfg)}"
                return f"{m['id']} 切片 {body}"
            add(match.start(), match.end(), "chinese_array_slice", zh_slice)
        # Chinese explicit ratio N:M (画幅 16:9, 宽高比 4:3, 压缩比 10:1, 配比 3:2, 比分 2:1) BEFORE _CLOCK!
        for match in re.finditer(r"(?<![A-Za-z0-9_:])(?P<a>\d{1,3}):(?P<b>\d{1,3})(?![A-Za-z0-9_:])", text):
            ctx_r = text[max(0, match.start() - 16):match.start()]
            if re.search(r"(?:比率|比例|比分|画幅|宽高比|纵横比|长宽比|压缩比|配比|对比|缩放|信噪比|胜率|战绩)[ \t:：为是约]*$", ctx_r):
                add(match.start(), match.end(), "chinese_ratio",
                    lambda m=match: _number(m["a"], "zh", cfg) + "比" + _number(m["b"], "zh", cfg))
        # Chinese duration before find_vits2_numbers misreads 00:05:30 as a clock time.
        _zh_dur_cues = cfg.get("duration_cues", {}).get("zh", [])
        if _zh_dur_cues:
            _zh_dur_re = re.compile(r"(?:" + "|".join(re.escape(c) for c in _zh_dur_cues) + r")[ \t:：为是约]*$")
            for match in _CLOCK.finditer(text):
                if _zh_dur_re.search(text[max(0, match.start() - 20):match.start()]):
                    add(match.start(), match.end(), "chinese_duration",
                        lambda m=match: _clock(m.group(), True, "zh", cfg))
        # Chinese numeric intervals like 置信区间为 [78.2, 86.6], x ∈ [0, 1], x ∈ [0, +∞), x ∈ (-∞, 0]
        _zh_iv_end = r"[+\-−]?(?:\d+(?:\.\d+)?|∞)"
        for match in re.finditer(
            r"(?P<lb>[\[(])[ \t]*(?P<a>" + _zh_iv_end + r")[ \t]*[,，][ \t]*(?P<b>" + _zh_iv_end + r")[ \t]*(?P<rb>[\])])",
            text,
        ):
            if match["lb"] == "(" and match["rb"] == ")" and "∞" not in match.group():
                continue
            pre_i = text[max(0, match.start() - 20):match.start()]
            suf_i = text[match.end():min(len(text), match.end() + 10)]
            def _iv_val(s):
                if s in ("∞", "+∞"):
                    return "正无穷"
                if s in ("-∞", "−∞"):
                    return "负无穷"
                return _number(s, "zh", cfg)
            if re.search(r"[∈∉][ \t]*$", pre_i):
                def _zh_iv_kind(lb, rb):
                    if lb == "[" and rb == "]":
                        return "闭区间"
                    if lb == "[" and rb == ")":
                        return "左闭右开区间"
                    if lb == "(" and rb == "]":
                        return "左开右闭区间"
                    return "开区间"
                add(match.start(), match.end(), "chinese_closed_interval",
                    lambda m=match: _zh_iv_kind(m["lb"], m["rb"]) + _iv_val(m["a"]) + "到" + _iv_val(m["b"]))
            elif re.search(r"(?:区间|范围|介于|之间|取值|位于|落在|在)[ \t:：为是在]*$", pre_i) or re.match(r"[ \t]*(?:之间|区间|内)", suf_i):
                add(match.start(), match.end(), "chinese_numeric_interval",
                    lambda m=match: _iv_val(m["a"]) + "到" + _iv_val(m["b"]))
        # Expectation E[X], E[X²], E[X^2] and tensor shape brackets [B, T, D], [N, C, H, W] (zero OOV '[', ']')
        for match in re.finditer(r"(?<![A-Za-z0-9_])E\[(?P<inner>[A-Za-z0-9+\-−, ²³^]{1,16})\]", text):
            def zh_expectation(m=match):
                inner = m["inner"].strip()
                inner = re.sub(r"([A-Za-z])²", lambda pm: pm.group(1).upper() + "的平方", inner)
                inner = re.sub(r"([A-Za-z])³", lambda pm: pm.group(1).upper() + "的立方", inner)
                inner = re.sub(r"([A-Za-z])\^2", lambda pm: pm.group(1).upper() + "的平方", inner)
                inner = re.sub(r"([A-Za-z])\^3", lambda pm: pm.group(1).upper() + "的立方", inner)
                if re.fullmatch(r"[A-Za-z]", inner):
                    inner = inner.upper()
                return "E " + inner
            add(match.start(), match.end(), "chinese_expectation", zh_expectation)
        for match in re.finditer(
            r"\[[ \t]*(?P<items>[A-Za-z0-9_*×]+(?:[ \t]*,[ \t]*[A-Za-z0-9_*×]+){1,5})[ \t]*\]",
            text,
        ):
            def zh_tensor_shape(m=match):
                items = [it.strip() for it in m["items"].split(",")]
                spoken_it = [
                    _number(it, "zh", cfg) if it.isdigit() else (" ".join(it.upper()) if len(it) == 1 and it.isalpha() else it)
                    for it in items
                ]
                return "，".join(spoken_it)
            add(match.start(), match.end(), "chinese_tensor_shape", zh_tensor_shape)
        # Advanced Chinese calculus/series/limits/norms/matrix/geometry expressions BEFORE _FORMULA_LIKE!
        # 1) Definite integral ∫₀^∞, ∫₀¹, or ∫_a^b + optional trailing dx/dt/dy
        for match in re.finditer(
            r"∫(?:(?P<lo1>[₀-₉]+)|_\{?(?P<lo2>[^}\s^⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)\}?)?(?:\^(?:\{(?P<hi1>[^}]+)\}|(?P<hi2>[∞A-Za-z0-9+\-−]+))|(?P<hi3>[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+))?",
            text,
        ):
            has_pre_int = bool(re.search(r"积分[ \t]*$", text[:match.start()]))
            def zh_int(m=match, pre_int=has_pre_int):
                lo = (m["lo1"].translate(_SUBSCRIPT_MAP) if m["lo1"] else m["lo2"]) or ""
                hi = m["hi1"] or m["hi2"] or (m["hi3"].translate(_SUPERSCRIPT_MAP) if m["hi3"] else "")
                def _b(s):
                    if s == "∞":
                        return "正无穷"
                    if s == "-∞" or s == "−∞":
                        return "负无穷"
                    if re.fullmatch(r"[+\-−]?\d+(?:\.\d+)?", s):
                        return _number(s, "zh", cfg)
                    return s.upper()
                if lo and hi:
                    return f"从{_b(lo)}到{_b(hi)} " if pre_int else f"从{_b(lo)}到{_b(hi)}积分 "
                return "" if pre_int else "积分 "
            add(match.start(), match.end(), "chinese_integral", zh_int)
        # 2) Summation ∑_{i=1}^n / Product ∏_{i=1}^n
        for match in re.finditer(
            r"(?P<op>[∑∏])(?:_\{(?P<lo>[^}]+)\})?(?:\^(?:\{(?P<hi1>[^}]+)\}|(?P<hi2>[∞A-Za-z0-9]+)))?",
            text,
        ):
            def zh_sum(m=match):
                verb = "求和" if m["op"] == "∑" else "连乘"
                lo, hi = m["lo"] or "", m["hi1"] or m["hi2"] or ""
                if lo and hi:
                    lo_s = re.sub(r"([A-Za-z])[ \t]*=[ \t]*(\d+)", lambda lm: f"{lm.group(1).upper()}等于{_number(lm.group(2), 'zh', cfg)}", lo)
                    hi_s = "正无穷" if hi == "∞" else (_number(hi, "zh", cfg) if hi.isdigit() else hi.upper())
                    return f"从{lo_s}到{hi_s}{verb} "
                return verb + " "
            add(match.start(), match.end(), "chinese_sum_prod", zh_sum)
        # 3) Limit lim_{x→0} or lim_{x 到 0}
        for match in re.finditer(
            r"\blim_\{(?P<var>[A-Za-z])[ \t]*(?:→|到)[ \t]*(?P<tgt>[+\-−∞A-Za-z0-9.]+)\}",
            text,
        ):
            def zh_lim(m=match):
                t = m["tgt"]
                t_s = "正无穷" if t == "∞" else ("负无穷" if t in ("-∞", "−∞") else (_number(t, "zh", cfg) if re.fullmatch(r"[+\-−]?\d+(?:\.\d+)?", t) else t.upper()))
                return f"当{m['var'].upper()}趋近于{t_s}时的极限 "
            add(match.start(), match.end(), "chinese_limit", zh_lim)
        # 4) Differential dx/dt/dy inside integral/derivative context (never split total derivative dy/dx!)
        for match in re.finditer(r"(?<![A-Za-z0-9_/])d(?P<v>[xytuv])(?![A-Za-z0-9_/])", text):
            if re.search(r"积分|∫|微分|导数", _context(text, match.start(), match.end())):
                add(match.start(), match.end(), "chinese_differential", lambda m=match: f"D {m['v'].upper()}")
        # 5) Vector/matrix norms ‖w‖₂², ‖w‖₂, ‖w‖_2, ‖w‖₁, ‖w‖
        for match in re.finditer(r"‖(?P<inner>[A-Za-z0-9+\-− ]+)‖(?:_(?P<p2>[0-9∞])|(?P<p>[₀-₉∞]))?(?P<exp>[²³])?", text):
            def zh_norm(m=match):
                ins = " ".join(c.upper() if c.isalpha() else c for c in m["inner"].strip())
                ps = ""
                p_raw = m["p"] or m["p2"]
                if p_raw:
                    ps = "无穷" if p_raw == "∞" else _number(p_raw.translate(_SUBSCRIPT_MAP), "zh", cfg)
                es = "的平方" if m["exp"] == "²" else ("的立方" if m["exp"] == "³" else "")
                return f"{ins}的{ps}范数{es}"
            add(match.start(), match.end(), "chinese_norm", zh_norm)
        # 6) Matrix transpose Aᵀ and inverse A⁻¹
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<m>[A-Za-z])(?:(?P<trp>ᵀ)|(?P<inv>⁻¹))", text):
            def zh_mat(m=match):
                return f"{m['m'].upper()}的转置" if m["trp"] else f"{m['m'].upper()}的逆"
            add(match.start(), match.end(), "chinese_matrix_op", zh_mat)
        # 7) Geometry ∠ABC, ∠ ABC, △ABC
        for match in re.finditer(r"(?P<sym>[∠△])[ \t]*(?P<pts>[A-Z]{1,4})(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_geom",
                lambda m=match: ("角 " if m["sym"] == "∠" else "三角形 ") + " ".join(m["pts"]))
        # 8) Modulo "(mod m)"
        for match in re.finditer(r"\([ \t]*mod[ \t]+(?P<m>[A-Za-z0-9]+)[ \t]*\)", text):
            def zh_mod(m=match):
                v = _number(m["m"], "zh", cfg) if m["m"].isdigit() else " ".join(c.upper() for c in m["m"])
                return f"模 {v}"
            add(match.start(), match.end(), "chinese_modulo", zh_mod)
        # 9) Section §3.2 and Numero №0086
        for match in re.finditer(r"§[ \t]*(?P<sec>\d+(?:\.\d+)*)", text):
            def zh_sec(m=match):
                parts = [_number(p, "zh", cfg) for p in m["sec"].split(".")]
                return "第" + "点".join(parts) + "节"
            add(match.start(), match.end(), "chinese_section_mark", zh_sec)
        for match in re.finditer(r"№[ \t]*(?P<num>\d+)", text):
            add(match.start(), match.end(), "chinese_numero", lambda m=match: _digits(m["num"], "zh", cfg) + "号")
        # Hashtag words (#AI智能体 -> AI智能体) and numbered refs (#42 -> 井号四十二) BEFORE general numbers!
        for match in re.finditer(r"(?<![A-Za-z0-9_])#(?P<w>[A-Za-z\u4e00-\u9fff][A-Za-z0-9_\u4e00-\u9fff]*)", text):
            add(match.start(), match.end(), "chinese_hashtag", lambda m=match: m["w"])
        for match in re.finditer(r"(?<![A-Za-z0-9_])#(?P<n>\d+)(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_hash_num", lambda m=match: "井号" + _number(m["n"], "zh", cfg))
    if language == "en":
        # English scientific notation with Unicode superscripts (6.02×10²³ -> six point zero two times ten to the power of twenty-three, 10⁻⁴ -> ten to the power of negative four)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?:(?P<coef>" + _NUM + r")[ \t]*[×*][ \t]*)?10(?P<sup>[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)(?![A-Za-z0-9_/])",
            text,
        ):
            def en_sci_sup(m=match):
                exp_raw = m["sup"].translate(_SUPERSCRIPT_MAP)
                exp_s = _number(exp_raw, "en", cfg)
                base = f"ten to the power of {exp_s}"
                return (f"{_number(m['coef'], 'en', cfg)} times {base}") if m["coef"] else base
            add(match.start(), match.end(), "en_sci_superscript", en_sci_sup)
        # English vector/matrix norms (‖x‖₂ -> L two norm of X, ‖x‖₂² -> squared L two norm of X)
        for match in re.finditer(r"‖(?P<inner>[A-Za-z0-9+\-− ]+)‖(?:_(?P<p2>[0-9∞])|(?P<p>[₀-₉∞]))?(?P<exp>[²³])?", text):
            def en_norm(m=match):
                ins = " ".join(c.upper() if c.isalpha() else c for c in m["inner"].strip())
                p_raw = m["p"] or m["p2"]
                ps = ""
                if p_raw:
                    ps = "L infinity " if p_raw == "∞" else ("L " + _number(p_raw.translate(_SUBSCRIPT_MAP), "en", cfg) + " ")
                es = " squared" if m["exp"] == "²" else (" cubed" if m["exp"] == "³" else "")
                return f"{ps}norm of {ins}{es}"
            add(match.start(), match.end(), "en_norm", en_norm)
        # English definite integral ∫₀¹, ∫₀^∞, ∫_a^b
        for match in re.finditer(
            r"∫(?:(?P<lo1>[₀-₉]+)|_\{?(?P<lo2>[^}\s^⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)\}?)?(?:\^(?:\{(?P<hi1>[^}]+)\}|(?P<hi2>[∞A-Za-z0-9+\-−]+))|(?P<hi3>[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+))?",
            text,
        ):
            def en_int(m=match):
                lo = (m["lo1"].translate(_SUBSCRIPT_MAP) if m["lo1"] else m["lo2"]) or ""
                hi = m["hi1"] or m["hi2"] or (m["hi3"].translate(_SUPERSCRIPT_MAP) if m["hi3"] else "")
                def _eb(s):
                    if s in ("∞", "+∞"):
                        return "infinity"
                    if s in ("-∞", "−∞"):
                        return "negative infinity"
                    if re.fullmatch(r"[+\-−]?\d+(?:\.\d+)?", s):
                        return _number(s, "en", cfg)
                    return s.upper()
                if lo and hi:
                    return f"integral from {_eb(lo)} to {_eb(hi)} "
                return "integral "
            add(match.start(), match.end(), "en_integral", en_int)
        # English expectation E[X], E[X²], E[X^2] (zero OOV '[', ']')
        for match in re.finditer(r"(?<![A-Za-z0-9_])E\[(?P<inner>[A-Za-z0-9+\-−, ²³^]{1,16})\]", text):
            def en_expectation(m=match):
                inner = m["inner"].strip()
                inner = re.sub(r"([A-Za-z])²", lambda pm: pm.group(1).upper() + " squared", inner)
                inner = re.sub(r"([A-Za-z])³", lambda pm: pm.group(1).upper() + " cubed", inner)
                inner = re.sub(r"([A-Za-z])\^2", lambda pm: pm.group(1).upper() + " squared", inner)
                inner = re.sub(r"([A-Za-z])\^3", lambda pm: pm.group(1).upper() + " cubed", inner)
                if re.fullmatch(r"[A-Za-z]", inner):
                    inner = inner.upper()
                return f"E of {inner}"
            add(match.start(), match.end(), "en_expectation", en_expectation)
        # English binary literals (0b1010 -> zero B one zero one zero)
        for match in re.finditer(r"(?<![A-Za-z0-9_])0[bB](?P<bits>[01]{2,32})(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "en_binary_literal",
                lambda m=match: "zero B " + _digits(m["bits"], "en", cfg))
        for match in re.finditer(r"\[[ \t]*(?P<a>[+\-−]?\d+(?:\.\d+)?)[ \t]*,[ \t]*(?P<b>[+\-−]?\d+(?:\.\d+)?)[ \t]*\]", text):
            if re.search(r"(?:∈|\bin\b|\binterval\b)[ \t]*$", text[max(0, match.start() - 20):match.start()], re.I):
                add(match.start(), match.end(), "en_closed_interval",
                    lambda m=match: "closed interval " + _number(m["a"], "en", cfg) + " to " + _number(m["b"], "en", cfg))
        # English conjugate/mean bar (z̄ -> Z bar, x̄ -> X bar) BEFORE _FORMULA_LIKE so "bar" is never spelled B A R!
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<v>[A-Za-z])\u0304", text):
            add(match.start(), match.end(), "en_conjugate_bar", lambda m=match: f"{m['v'].upper()} bar")
        # English summation ∑_{i=1}^n / product ∏_{k=1}^{n}
        for match in re.finditer(
            r"(?P<op>[∑∏])(?:_\{(?P<lo>[^}]+)\})?(?:\^(?:\{(?P<hi1>[^}]+)\}|(?P<hi2>[∞A-Za-z0-9]+)))?",
            text,
        ):
            def en_sum(m=match):
                verb = "sum" if m["op"] == "∑" else "product"
                lo, hi = m["lo"] or "", m["hi1"] or m["hi2"] or ""
                if lo and hi:
                    lo_s = re.sub(r"([A-Za-z])[ \t]*=[ \t]*(\d+)", lambda lm: f"{lm.group(1).upper()} equals {_number(lm.group(2), 'en', cfg)}", lo)
                    hi_s = "infinity" if hi == "∞" else (_number(hi, "en", cfg) if hi.isdigit() else hi.upper())
                    return f"{verb} from {lo_s} to {hi_s} "
                return verb + " "
            add(match.start(), match.end(), "en_sum_prod", en_sum)
        # English DMS geographic/angular coordinates (39°54′27″N -> thirty-nine degrees fifty-four minutes twenty-seven seconds north)
        _en_compass = {"N": "north", "S": "south", "E": "east", "W": "west"}
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<d>\d+(?:\.\d+)?)°(?P<m>\d+(?:\.\d+)?)[′'](?:(?P<s>\d+(?:\.\d+)?)[″\"])?(?:[ \t]*(?P<dir>[NSEW]))?(?![A-Za-z0-9_])",
            text,
        ):
            def en_dms(m=match):
                out = f"{_number(m['d'], 'en', cfg)} degrees {_number(m['m'], 'en', cfg)} minutes"
                if m["s"] is not None:
                    out += f" {_number(m['s'], 'en', cfg)} seconds"
                if m["dir"]:
                    out += " " + _en_compass[m["dir"]]
                return out
            add(match.start(), match.end(), "en_dms_coord", en_dms)
        # English vector calculus & Greek-subscript ratios (∇·E, ∇×B, ∇²u, ρ/ε₀, ε₀)
        for match in re.finditer(r"∇[ \t]*[·•][ \t]*(?P<v>[A-Za-z])(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "en_div_op", lambda m=match: f"del dot {m['v'].upper()}")
        for match in re.finditer(r"∇[ \t]*×[ \t]*(?P<v>[A-Za-z])(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "en_curl_op", lambda m=match: f"del cross {m['v'].upper()}")
        for match in re.finditer(r"∇²[ \t]*(?P<v>[A-Za-z])(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "en_laplacian", lambda m=match: f"del squared {m['v'].upper()}")
        for match in re.finditer(r"(?P<n>[" + _GREEK_CHARS + r"πA-Za-z])/(?P<d>[" + _GREEK_CHARS + r"π])(?P<sub>[₀-₉]+)?", text):
            def en_greek_div(m=match):
                ns = _GREEK_EN.get(m["n"], "pi" if m["n"] == "π" else m["n"].upper())
                ds = _GREEK_EN.get(m["d"], "pi" if m["d"] == "π" else m["d"])
                if m["sub"]:
                    ds += " " + _number(m["sub"].translate(_SUBSCRIPT_MAP), "en", cfg)
                return f"{ns} divided by {ds}"
            add(match.start(), match.end(), "en_greek_div", en_greek_div)
        for match in re.finditer(r"(?P<g>[" + _GREEK_CHARS + r"π])(?P<sub>[₀-₉]+)", text):
            add(match.start(), match.end(), "en_greek_sub",
                lambda m=match: f"{_GREEK_EN.get(m['g'], 'pi')} {_number(m['sub'].translate(_SUBSCRIPT_MAP), 'en', cfg)}")
        _en_logic_sets = {"∀": "for all ", "∃": "there exists ", "ℝ": "real numbers", "ℤ": "integers", "ℕ": "natural numbers", "ℂ": "complex numbers", "∅": "empty set"}
        for match in re.finditer("[" + "".join(re.escape(k) for k in _en_logic_sets) + "]", text):
            add(match.start(), match.end(), "en_logic_set", lambda ch=match.group(): _en_logic_sets[ch])
        for match in re.finditer(r"∈", text):
            add(match.start(), match.end(), "en_element_of", lambda: "in")
    code_cue = _IDENTIFIER_CUES[language] + (r"|code" if language == "en" else "")
    code_prefix = re.compile(r"(?<![A-Za-z0-9_])(?:" + code_cue + r")" + bridge +
                             r"[ \t:：#=—–\"'「]*$", re.I)
    for match in _CODE.finditer(text):
        if not code_prefix.search(text[max(0, match.start()-64):match.start()]):
            continue
        def code(m=match):
            pieces = []
            for char in m.group():
                if char.isdigit():
                    pieces.append(cfg["digits"][language][int(char)])
                elif char.isalpha():
                    pieces.append(cfg["letters"][language].get(char.lower(), char))
                else:
                    pieces.append(cfg["literal_symbol_words"][char][language])
            return _join(pieces, language)
        add(match.start(), match.end(), "verification_code", code)
    if language == "zh":
        # Prerelease version tags (e.g. v0.9.4-beta, v2.1.0-rc1, v2.14.3-alpha.1) MUST run before plain _VERSION.
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<v>[vV]\d+(?:\.\d+)+)-(?P<tag>alpha|beta|rc)(?P<dot>\.)?(?P<tn>\d*)(?![A-Za-z0-9_])",
            text,
            re.I,
        ):
            def zh_prerelease(m=match):
                parts = m["v"].lstrip("vV").split(".")
                spoken_parts = [
                    _digits(p, "zh", cfg) if len(p) >= 4 or (len(p) > 1 and p.startswith("0")) else _number(p, "zh", cfg)
                    for p in parts
                ]
                tag = m["tag"].lower()
                tag_spoken = "R C" if tag == "rc" else tag
                if m["tn"]:
                    tag_spoken += (" 点 " if m["dot"] else " ") + _number(m["tn"], "zh", cfg)
                return "V" + cfg["operator_words"]["zh"]["dot"].join(spoken_parts) + " " + tag_spoken
            add(match.start(), match.end(), "chinese_prerelease_version", zh_prerelease)
        # Version ranges like v17-v18, V1.0-V2.0, v2.1.0~v3.2.0 -> V 十七到 V 十八
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])[vV](?P<v1>\d+(?:\.\d+)*)[ \t]*[-–—~～][ \t]*[vV](?P<v2>\d+(?:\.\d+)*)(?![A-Za-z0-9_]|\.\d)",
            text,
        ):
            def zh_ver_range(m=match):
                def _fmt_v(raw_v):
                    parts = raw_v.split(".")
                    if len(parts) == 1:
                        return "V " + _number(parts[0], "zh", cfg)
                    sp = [
                        _digits(p, "zh", cfg) if len(p) >= 4 or (len(p) > 1 and p.startswith("0")) else _number(p, "zh", cfg)
                        for p in parts
                    ]
                    return "V" + cfg["operator_words"]["zh"]["dot"].join(sp)
                return f"{_fmt_v(m['v1'])}到{_fmt_v(m['v2'])}"
            add(match.start(), match.end(), "chinese_version_range", zh_ver_range)
    for match in _VERSION.finditer(text):
        value = match.group("v1") or match.group("v2")
        start = match.start("v1") if match.group("v1") else match.start("v2")
        def version(value=value):
            parts = value.lstrip("vV").split(".")
            def component(part):
                return _digits(part, language, cfg) if len(part) >= 4 or (len(part) > 1 and part.startswith("0")) else _number(part, language, cfg)
            pieces = [component(parts[0])]
            for part in parts[1:]:
                pieces.extend([cfg["operator_words"][language]["dot"], component(part)])
            spoken = _join(pieces, language)
            if value[:1].lower() == "v":
                prefix = cfg["version_prefix_words"][language]["lower" if value[0] == "v" else "upper"]
                return _join([prefix, spoken], language)
            return spoken
        add(start, start + len(value), "version", version)
    if language == "zh":
        # Single-number major versions like V20, V18, v3 (after lexical_spans so V100 GPU stays intact).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<vp>[vV])(?P<vn>[1-9]\d?)(?![A-Za-z0-9_.]|\d)",
            text,
        ):
            add(match.start(), match.end(), "chinese_major_version",
                lambda m=match: "V " + _number(m["vn"], "zh", cfg))
        # Software/framework name + dotted X.Y.Z version (e.g. TensorRT 10.13.1, Ubuntu 22.04.3, torch 等于 2.5.1).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<sw>[A-Za-z][A-Za-z0-9+]{1,15})[ \t]+(?:等于[ \t]+)?(?P<ver>\d+(?:\.\d+){2,})(?![A-Za-z0-9_]|\.\d)",
            text,
        ):
            if match["sw"].upper() in {"CIDR", "IP", "IPV4", "DNS", "GW", "GATEWAY", "HOST", "MASK", "SUBNET"}:
                continue
            if len(match["ver"].split(".")) == 4 and text[match.end():match.end() + 1] == "/":
                continue
            def zh_sw_ver(m=match):
                parts = m["ver"].split(".")
                spoken_parts = [
                    _digits(p, "zh", cfg) if len(p) >= 4 or (len(p) > 1 and p.startswith("0")) else _number(p, "zh", cfg)
                    for p in parts
                ]
                eq = " 等于 " if "等于" in m.group(0) else " "
                return m["sw"] + eq + cfg["operator_words"]["zh"]["dot"].join(spoken_parts)
            add(match.start(), match.end(), "chinese_software_version", zh_sw_ver)
        # Compact brand/acronym + dotted version without space (e.g. USB3.0, HDMI2.1, CUDA12.8).
        # Runs after lexical_spans and _VERSION so curated entries and V3.2.0 retain priority.
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<brand>[A-Za-z]{2,12})(?P<ver>\d+(?:\.\d+)+)(?![A-Za-z0-9_]|\.\d)",
            text,
        ):
            def zh_brand_ver(m=match):
                parts = m["ver"].split(".")
                spoken_parts = [
                    _digits(p, "zh", cfg) if len(p) >= 4 or (len(p) > 1 and p.startswith("0")) else _number(p, "zh", cfg)
                    for p in parts
                ]
                return m["brand"] + " " + cfg["operator_words"]["zh"]["dot"].join(spoken_parts)
            add(match.start(), match.end(), "chinese_brand_version", zh_brand_ver)
        # Uppercase alphanumeric ticket/code IDs without mandatory cue (e.g. MR-0719, PR-468, BUG-1024, CVE-2026-12345).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<prefix>[A-Z]{1,6})-(?P<digits>\d{2,8})(?:-(?P<digits2>\d{2,8}))?(?P<suffix>[A-Z]{0,3})(?![A-Za-z0-9_]|\.\d)",
            text,
        ):
            if len(match["prefix"]) == 1 and (
                has_explicit_math_context(text, match.start())
                or re.search(r"[=<>≤≥≠≈+×÷^]", _context(text, match.start(), match.end()))
            ):
                continue
            def zh_ticket_code(m=match):
                pre = " ".join(m["prefix"]) if len(m["prefix"]) == 2 else m["prefix"]
                num = _digits(m["digits"], "zh", cfg)
                num2 = (" " + _digits(m["digits2"], "zh", cfg)) if m["digits2"] else ""
                suf = (" " + " ".join(m["suffix"])) if m["suffix"] else ""
                return f"{pre} {num}{num2}{suf}"
            add(match.start(), match.end(), "chinese_ticket_code", zh_ticket_code)
        # Finance basis points (bps / bp in bond/rate context -> 个基点, NOT 比特每秒!)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.\-−])(?P<n>[+\-−]?\d+(?:\.\d+)?)[ \t]*(?:bps|bp|BPs|BP)(?![A-Za-z0-9_/])",
            text,
        ):
            if re.search(r"基点|国债|利率|收益率|利差|降息|加息|LPR|央行|美联储|债市|理财|存款|贷款|息差|按揭", _context(text, match.start(), match.end()), re.I):
                add(match.start(), match.end(), "chinese_basis_points",
                    lambda m=match: _number(m["n"], "zh", cfg) + "个基点")
        # Vector calculus (∇·E, ∇×B, ∇²u), higher-order/signed partial derivatives (∂²u/∂t², -∂B/∂t, ∂L/∂w), Greek subscripts (ε₀, μ₀J, ρ/ε₀)
        for match in re.finditer(r"∇[ \t]*[·•][ \t]*(?P<v>[A-Za-z])(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_div_op", lambda m=match: f"梯度点乘 {m['v'].upper()}")
        for match in re.finditer(r"∇[ \t]*×[ \t]*(?P<v>[A-Za-z])(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_curl_op", lambda m=match: f"梯度叉乘 {m['v'].upper()}")
        for match in re.finditer(r"∇²[ \t]*(?P<v>[A-Za-z])(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "chinese_laplacian", lambda m=match: f"拉普拉斯 {m['v'].upper()}")
        for match in re.finditer(
            r"(?P<neg>-(?=[ \t]*∂))?[ \t]*∂(?P<ord>[²³])?(?P<num>[A-Za-z\u0370-\u03ff])(?:/∂(?P<den>[A-Za-z\u0370-\u03ff])(?P<dord>[²³])?)?",
            text,
        ):
            def zh_partial(m=match):
                neg_s = "负" if m["neg"] else ""
                ord_s = "二阶" if m["ord"] == "²" else ("三阶" if m["ord"] == "³" else "")
                n_s = _GREEK_ZH.get(m["num"], m["num"].upper())
                if m["den"]:
                    d_s = _GREEK_ZH.get(m["den"], m["den"].upper())
                    dord_s = "平方" if m["dord"] == "²" else ("立方" if m["dord"] == "³" else "")
                    return f"{neg_s}{ord_s}偏 {n_s} 比偏 {d_s}{dord_s}"
                return f"{neg_s}{ord_s}偏 {n_s}"
            add(match.start(), match.end(), "chinese_partial_deriv", zh_partial)
        for match in re.finditer(r"(?P<n>[" + _GREEK_CHARS + r"πA-Za-z])/(?P<d>[" + _GREEK_CHARS + r"π])(?P<sub>[₀-₉]+)?", text):
            clause_gd = re.split(r"[，,。；;！？!\n]", text[:match.start()])[-1]
            if "=" in clause_gd or "等于" in clause_gd:
                def zh_greek_div(m=match):
                    ns = "派" if m["n"] == "π" else _GREEK_ZH.get(m["n"], m["n"].upper())
                    ds = "派" if m["d"] == "π" else _GREEK_ZH.get(m["d"], m["d"])
                    if m["sub"]:
                        ds += _number(m["sub"].translate(_SUBSCRIPT_MAP), "zh", cfg)
                    return f"{ns} 除以 {ds}"
                add(match.start(), match.end(), "chinese_greek_div", zh_greek_div)
        for match in re.finditer(r"(?P<g>[" + _GREEK_CHARS + r"π])(?P<sub>[₀-₉]+)(?P<tail>[A-Z](?![A-Za-z0-9_]))?", text):
            def zh_greek_sub(m=match):
                gs = "派" if m["g"] == "π" else _GREEK_ZH[m["g"]]
                out = gs + _number(m["sub"].translate(_SUBSCRIPT_MAP), "zh", cfg)
                if m["tail"]:
                    out += " " + m["tail"]
                return out
            add(match.start(), match.end(), "chinese_greek_sub", zh_greek_sub)
        for match in re.finditer(r"(?<![A-Za-z0-9_])d(?P<y>[a-z])/d(?P<x>[a-z])(?![A-Za-z0-9_])", text):
            if re.search(r"导数|微分|微积分|积分|方程|函数|求导|斜率|公式|梯度|=", _context(text, match.start(), match.end())):
                add(match.start(), match.end(), "chinese_total_deriv",
                    lambda m=match: f"D {m['y'].upper()} 比 D {m['x'].upper()}")
        # Equation leading into negated summation/integral (e.g. H = -∑ -> H 等于 负∑)
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<lhs>[A-Za-z])[ \t]*=[ \t]*-(?=[ \t]*[∑∫∏])", text):
            add(match.start(), match.end(), "chinese_eq_neg_op",
                lambda m=match: f"{m['lhs'].upper()} 等于 负")
        # LaTeX Greek subscript ratio in ML papers (e.g. r = π_θ / π_old -> R 等于 派 西塔 除以 派 old)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<lhs>[A-Za-z])[ \t]*=[ \t]*(?P<a1>[π" + _GREEK_CHARS + r"])_(?P<a2>[A-Za-z0-9" + _GREEK_CHARS + r"]+)"
            r"[ \t]*/[ \t]*(?P<b1>[π" + _GREEK_CHARS + r"])_(?P<b2>[A-Za-z0-9" + _GREEK_CHARS + r"]+)(?![A-Za-z0-9_])",
            text,
        ):
            def zh_latex_ratio(m=match):
                def _g(tok):
                    if tok == "π":
                        return "派"
                    return _GREEK_ZH.get(tok, tok)
                return f"{m['lhs'].upper()} 等于 {_g(m['a1'])} {_g(m['a2'])} 除以 {_g(m['b1'])} {_g(m['b2'])}"
            add(match.start(), match.end(), "chinese_latex_greek_ratio", zh_latex_ratio)
        # Year-month range (e.g. 2026.05-2026.10, 2026-02-2026-07) and standalone year-month (e.g. 2026.10, 2026-02).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_./+−-])(?P<y1>(?:19|20)\d{2})[./-](?P<m1>0[1-9]|1[0-2])"
            r"[ \t]*[-–—~～][ \t]*(?P<y2>(?:19|20)\d{2})[./-](?P<m2>0[1-9]|1[0-2])(?![A-Za-z0-9_]|[./-]\d)",
            text,
        ):
            if has_explicit_math_context(text, match.start()):
                continue
            add(match.start(), match.end(), "chinese_year_month_range",
                lambda m=match: (
                    f"{_digits(m['y1'], 'zh', cfg)}年{_integer(int(m['m1']), 'zh')}月到"
                    f"{_digits(m['y2'], 'zh', cfg)}年{_integer(int(m['m2']), 'zh')}月"
                ))
        for match in re.finditer(
            r"(?<![A-Za-z0-9_./+−-])(?P<y>(?:19|20)\d{2})[./-](?P<m>0[1-9]|1[0-2])(?![A-Za-z0-9_]|[./-]\d)",
            text,
        ):
            prefix = text[max(0, match.start() - 48):match.start()]
            suffix = text[match.end():]
            if (has_explicit_math_context(text, match.start())
                    or _ZH_DECIMAL_LABEL.search(prefix)
                    or identifier_prefix.search(prefix)
                    or re.search(r"(?:version|ver\.?|版本(?:号)?)[ \t:：]*$", prefix, re.I)
                    or re.match(r"[ \t]*(?:[%％℃℉元块万亿千百]|美元|欧元|日元|英镑|人民币|[A-Za-zμµΩ°])", suffix)):
                continue
            add(match.start(), match.end(), "chinese_year_month",
                lambda m=match: f"{_digits(m['y'], 'zh', cfg)}年{_integer(int(m['m']), 'zh')}月")
        for match in _ZH_DATE_RANGE.finditer(text):
            # Without a year or a calendar cue, month/day can be a fraction
            # and dotted pairs can be decimals or version components.
            if has_explicit_math_context(text, match.start()) or not (
                    re.match(r"\d{4}", match["first"]) or re.match(r"\d{4}", match["last"])
                    or _ZH_DATE_CUE.search(_context(text, match.start(), match.end()))):
                continue
            add(match.start(), match.end(), "date_range",
                lambda m=match: _zh_date_range(m["first"], m["last"], cfg))
    for match in _DATE.finditer(text):
        local = _context(text, match.start(), match.end())
        if any(cue in local for cue in ("พ.ศ.", "佛历", "佛曆", "buddhist")):
            add(match.start(), match.end(), "calendar_requires_context", lambda m=match: m.group())
        else:
            dative = language == "de" and bool(re.search(r"\bam\s*$", text[:match.start()], re.I))
            accusative = language == "ru" and bool(re.search(r"\bна[ \t]+$", text[:match.start()], re.I))
            label = re.search(r"วันที่[ \t]*$", text[:match.start()]) if language == "th" else None
            def _render_iso(m=match, d=dative, a=accusative):
                try:
                    return _date(m.group(), language, cfg, german_dative=d, russian_accusative=a)
                except ValueError:
                    # Invalid calendar date (e.g. 2026-02-30): read segments literally so
                    # downstream Chinese G2P never reads "-02-30" as negative numbers ("负二 负三十").
                    parts = re.split(r"[-/]", m.group())
                    sep = cfg["operator_words"][language]["dash"] if "-" in m.group() else cfg["operator_words"][language]["slash"]
                    out_p = []
                    for i, seg_d in enumerate(parts):
                        if i:
                            out_p.append(sep)
                        out_p.append(_digits(seg_d, language, cfg))
                    return _join(out_p, language)
            add(label.start() if label else match.start(), match.end(), "iso_date", _render_iso)
    # Numeric dates are only interpreted with an explicit calendar cue.  In
    # English a day/month pair below 13 is ambiguous without a locale.
    date_cues = {
        "en": r"\b(?:date(?:\s+is)?|dated|on|from|to|until|through|by|since)",
        "de": r"\b(?:datum(?:\s+ist)?|am|vom|bis(?:\s+zum)?|ab(?:\s+dem)?|seit(?:\s+dem)?|zum)",
        "fr": r"\b(?:date(?:\s+est)?(?:\s+le)?|le|du|au|jusqu['’]au|dès\s+le)",
        "es": r"\b(?:fecha(?:\s+es)?(?:\s+el)?|el|del|al)",
        "ru": r"(?:дата|датой|на|от|с|по|до)",
        "ja": r"(?:日付(?:は|が|：|:)?|日時(?:は|が|：|:)?)",
        "th": r"วันที่",
    }
    pattern = r"(?<![A-Za-z0-9_./-])(?P<a>\d{1,4})(?P<sep>[/.])(?P<b>\d{1,2})(?P=sep)(?P<c>\d{1,4})(?![A-Za-z0-9_]|[./-]\d)"
    if language in date_cues:
        for match in re.finditer(pattern, text):
            prefix = text[max(0, match.start()-40):match.start()]
            calendar_prefix = re.search(date_cues[language] + r"[ \t:：]*$", prefix, re.I)
            suffix = text[match.end():]
            calendar_suffix = (
                language == "ja" and len(match["a"]) == 4 and
                re.match(r"(?:に|の|から|まで|は)", suffix)
            ) or (
                language == "th" and len(match["c"]) == 4 and
                re.match(r"[ \t]*(?:เป็น|ตรงกับ)[ \t]*วัน(?:จันทร์|อังคาร|พุธ|พฤหัสบดี|ศุกร์|เสาร์|อาทิตย์)", suffix)
            )
            if not calendar_prefix and not calendar_suffix:
                continue
            if has_explicit_math_context(text, match.start()):
                continue
            local = _context(text, match.start(), match.end())
            if any(cue in local for cue in ("พ.ศ.", "佛历", "佛曆", "buddhist")):
                add(match.start(), match.end(), "calendar_requires_context", lambda m=match: m.group())
                continue
            a, b, c = match.group("a", "b", "c")
            if len(a) == 4 and len(c) <= 2:
                year, month, day = a, b, c
            elif len(c) == 4 and len(a) <= 2 and language != "ja":
                if language == "en" and int(a) <= 12 and int(b) <= 12:
                    add(match.start(), match.end(), "ambiguous_date_format", lambda m=match: m.group())
                    continue
                year, month, day = (c, a, b) if language == "en" else (c, b, a)
            else:
                add(match.start(), match.end(), "ambiguous_date_format", lambda m=match: m.group())
                continue
            raw = f"{year}-{month}-{day}"
            try:
                date(int(year), int(month), int(day))
            except ValueError:
                add(match.start(), match.end(), "invalid_date", lambda m=match: m.group())
                continue
            dative = language == "de" and bool(re.search(r"\b(?:am|vom|zum|ab(?:\s+dem)?|seit(?:\s+dem)?|bis(?:\s+zum)?)\s*$", prefix, re.I))
            accusative = language == "ru" and bool(re.search(r"(?:^|\s)на\s*$", prefix, re.I))
            label = re.search(r"วันที่[ \t]*$", prefix) if language == "th" else None
            start = match.start() - len(prefix) + label.start() if label else match.start()
            add(start, match.end(), "calendar_date", lambda value=raw, d=dative, a=accusative:
                _date(value, language, cfg, german_dative=d, russian_accusative=a))
    if language == "de":
        for match in re.finditer(r"\b(?:am|vom|bis(?:\s+zum)?|ab(?:\s+dem)?|seit(?:\s+dem)?|zum)\s+(?P<day>\d{1,2})\.(?P<month>\d{1,2})\."
                                 r"(?P<year>\d{4})(?![A-Za-z0-9_]|\.\d)", text, re.I):
            raw = f"{match['year']}-{match['month']}-{match['day']}"
            add(match.start("day"), match.end("year"), "german_date",
                lambda value=raw: _date(value, language, cfg, german_dative=True))
    if language == "en":
        _en_abbr_months = {
            "jan": "January", "feb": "February", "mar": "March", "apr": "April",
            "jun": "June", "jul": "July", "aug": "August", "sep": "September",
            "sept": "September", "oct": "October", "nov": "November", "dec": "December",
        }
        months = "|".join(re.escape(month) for month in cfg["months"]["en"])
        abbr_pat = "|".join(re.escape(k) + r"\.?" for k in sorted(_en_abbr_months, key=len, reverse=True))
        for match in re.finditer(r"\b(?P<month>" + months + r"|" + abbr_pat + r")\s+(?P<day>\d{1,2})"
                                 r"(?:st|nd|rd|th)?(?![A-Za-z0-9_.])", text, re.I):
            year = re.match(r"(?:[ \t]*,[ \t]*|[ \t]+)(\d{4})(?!\d)", text[match.end():])
            date_cue = re.search(r"\b(?:on|dated|date(?: is)?|from|to|until|through|by|since)\s*$", text[:match.start()], re.I)
            if not year and not date_cue:
                continue
            def named_date(m=match, y=int(year[1]) if year else 2000):
                raw_m = m["month"].rstrip(".")
                full_m = _en_abbr_months.get(raw_m.lower(), raw_m)
                month = [name.lower() for name in cfg["months"]["en"]].index(full_m.lower()) + 1
                date(y, month, int(m["day"]))
                return full_m + " " + _integer(int(m["day"]), "en", to="ordinal")
            add(match.start(), match.end(), "english_named_date", named_date)
        # English currency+magnitude ($1.5B, $250M, $45K), K+ counts (100K+), multipliers (3.5x), common fractions (1/4, 3/4)
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<cur>[$€£])(?P<n>\d+(?:\.\d+)?)(?P<mag>[KMBT])(?![A-Za-z0-9_])", text):
            def en_cur_mag(m=match):
                m_word = {"K": "thousand", "M": "million", "B": "billion", "T": "trillion"}[m["mag"]]
                c_word = {"$": "dollars", "€": "euros", "£": "pounds"}[m["cur"]]
                return f"{_number(m['n'], 'en', cfg)} {m_word} {c_word}"
            add(match.start(), match.end(), "en_currency_mag", en_cur_mag)
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<n>\d+(?:\.\d+)?)(?P<mag>[KMB])\+(?![A-Za-z0-9_])", text):
            def en_k_plus(m=match):
                m_word = {"K": "thousand", "M": "million", "B": "billion"}[m["mag"]]
                return f"{_number(m['n'], 'en', cfg)} {m_word} plus"
            add(match.start(), match.end(), "en_mag_plus", en_k_plus)
        # English 24/7, aspect ratios (16:9, 21:9, 4:3), AV resolutions (4K@60Hz, 1080p@120fps), multiplier ranges (3.2x–5.4x), fiscal periods (Q1–Q4, H1, FY2025)
        for match in re.finditer(r"(?<![A-Za-z0-9_])24/7(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "en_24_7", lambda: "twenty-four seven")
        for match in re.finditer(r"(?<![A-Za-z0-9_:])(?P<a>16|21|32|4|3|9):(?P<b>9|10|3|2|16)(?![A-Za-z0-9_:])", text):
            if (match["a"], match["b"]) in {("16", "9"), ("21", "9"), ("32", "9"), ("16", "10"), ("4", "3"), ("3", "2"), ("9", "16")}:
                if re.search(r"\b(?:aspect|ratio|screen|display|video|widescreen|format)\b", _context(text, match.start(), match.end()), re.I):
                    add(match.start(), match.end(), "en_aspect_ratio",
                        lambda m=match: f"{_number(m['a'], 'en', cfg)} by {_number(m['b'], 'en', cfg)}")
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<res>(?:2|4|8)K|(?:480|720|1080|1440|2160)[pPiI])[ \t]*@[ \t]*(?P<rate>\d+(?:\.\d+)?)[ \t]*(?P<ru>fps|FPS|Hz|hz)(?![A-Za-z0-9_])",
            text,
        ):
            def en_av_res(m=match):
                res = m["res"]
                num_part, suf = res[:-1], res[-1].upper()
                res_s = ("ten eighty" if num_part == "1080" else _number(num_part, "en", cfg)) + " " + suf
                ru_key = "fps" if m["ru"].lower() == "fps" else "Hz"
                return f"{res_s} at {_quantity(m['rate'], ru_key, 'en', cfg)}"
            add(match.start(), match.end(), "en_av_resolution", en_av_res)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<n1>(?:[1-9]\d*|\d+\.\d+))[xX][ \t]*[-–—][ \t]*(?P<n2>(?:[1-9]\d*|\d+\.\d+))[xX](?![A-Za-z0-9_])",
            text,
        ):
            add(match.start(), match.end(), "en_multiplier_range",
                lambda m=match: f"{_number(m['n1'], 'en', cfg)} times to {_number(m['n2'], 'en', cfg)} times")
        for match in re.finditer(r"(?<![A-Za-z0-9_])Q(?P<q1>[1-4])[ \t]*[-–—][ \t]*Q(?P<q2>[1-4])(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "en_quarter_range",
                lambda m=match: f"Q {_number(m['q1'], 'en', cfg)} to Q {_number(m['q2'], 'en', cfg)}")
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<k>Q|H)(?P<n>[1-4])(?![A-Za-z0-9_])", text):
            if match["k"] == "Q" or match["n"] in {"1", "2"}:
                add(match.start(), match.end(), "en_fiscal_quarter",
                    lambda m=match: f"{m['k']} {_number(m['n'], 'en', cfg)}")
        for match in re.finditer(r"(?<![A-Za-z0-9_])FY[ \t]*(?P<y>(?:19|20)\d{2})(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "en_fiscal_year",
                lambda m=match: "F Y " + _number(m["y"], "en", cfg))
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?<!0)(?P<n>(?:[1-9]\d*|\d+\.\d+))[xX](?![A-Za-z0-9_])", text):
            clause_en = re.split(r"[,.;!?\n]", text[:match.start()])[-1]
            tail_en = re.split(r"[,.;!?\n]", text[match.end():], maxsplit=1)[0]
            if not has_explicit_math_context(text, match.start()) and not re.search(r"[=<>≤≥≠≈^²³]|\b(?:quadratic|equation|formula|polynomial|solve)\b", clause_en + " " + tail_en, re.I):
                add(match.start(), match.end(), "en_multiplier", lambda m=match: _number(m["n"], "en", cfg) + " times")
        _en_fracs = {"1/2": "one half", "1/3": "one third", "2/3": "two thirds", "1/4": "one quarter", "3/4": "three quarters"}
        for match in re.finditer(r"(?<![A-Za-z0-9_./])(1/2|1/3|2/3|1/4|3/4)(?![A-Za-z0-9_/]|\.\d)", text):
            if not has_explicit_math_context(text, match.start()) or re.search(r"_[A-Za-z0-9]", text[max(0, match.start() - 16):match.start()]):
                add(match.start(), match.end(), "en_common_frac", lambda f=match.group(1): _en_fracs[f])
        # English clock range with AM/PM (3:30 PM - 5:00 PM)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_:])(?P<t1>\d{1,2}:\d{2})[ \t]*(?P<ap1>AM|PM|a\.m\.|p\.m\.)[ \t]*[-–—][ \t]*(?P<t2>\d{1,2}:\d{2})[ \t]*(?P<ap2>AM|PM|a\.m\.|p\.m\.)",
            text,
            re.I,
        ):
            def en_ampm_range(m=match):
                return f"{_clock(m['t1'], False, 'en', cfg)} {m['ap1']} to {_clock(m['t2'], False, 'en', cfg)} {m['ap2']}"
            add(match.start(), match.end(), "en_ampm_clock_range", en_ampm_range)
    # Multilingual clock ranges, showroom specs, ordinals, multipliers & EU/RU currency shorthands (de/fr/es/ru)
    if language == "de":
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<n>\d+(?:[.,]\d+)?)[ \t]*(?P<mag>Mio\.|Mrd\.)(?:[ \t]*€)?", text):
            def de_mag_cur(m=match):
                w = _number(m["n"], "de", cfg)
                mw = "Millionen" if m["mag"].startswith("Mio") else "Milliarden"
                return f"{w} {mw} Euro" if "€" in m.group(0) else f"{w} {mw}"
            add(match.start(), match.end(), "de_mag_currency", de_mag_cur)
        for match in re.finditer(r"(?<![A-Za-z0-9_])24/7(?:-Betrieb)?(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "de_24_7",
                lambda m=match: "vierundzwanzig sieben Betrieb" if "Betrieb" in m.group(0) else "vierundzwanzig sieben")
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<n>\d+(?:,\d+)?)[xX](?![A-Za-z0-9_])", text):
            if not has_explicit_math_context(text, match.start()):
                add(match.start(), match.end(), "de_multiplier", lambda m=match: _number(m["n"], "de", cfg) + " Mal")
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<res>(?:2|4|8)K|(?:480|720|1080|1440|2160)[pPiI])[ \t]*@[ \t]*(?P<rate>\d+(?:[.,]\d+)?)[ \t]*(?P<ru>fps|FPS|Hz|hz)(?![A-Za-z0-9_])",
            text,
        ):
            def de_av(m=match):
                res = m["res"]
                res_s = _number(res[:-1], "de", cfg) + " " + res[-1].upper()
                ru_key = "fps" if m["ru"].lower() == "fps" else "Hz"
                return f"{res_s} bei {_quantity(m['rate'], ru_key, 'de', cfg)}"
            add(match.start(), match.end(), "de_av_resolution", de_av)
    if language in {"de", "es"}:
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<whole>\d{1,3}(?:\.\d{3})+)(?:,(?P<cents>\d{1,2}))?[ \t]*€", text):
            def eu_cur(m=match):
                w = _number(m["whole"].replace(".", ""), language, cfg)
                if m["cents"] and int(m["cents"]) > 0:
                    c_unit = "Cent" if language == "de" else "céntimos"
                    return f"{w} Euro {_number(str(int(m['cents'])), language, cfg)} {c_unit}" if language == "de" else f"{w} euros con {_number(str(int(m['cents'])), language, cfg)} {c_unit}"
                return f"{w} Euro" if language == "de" else f"{w} euros"
            add(match.start(), match.end(), "eu_grouped_euro", eu_cur)
    if language == "es":
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<n>\d+(?:[.,]\d+)?)[ \t]*(?P<mag>Md€|M€)(?![A-Za-z0-9_])", text):
            def es_mag_eur(m=match):
                w = _number(m["n"], "es", cfg)
                return f"{w} mil millones de euros" if m["mag"] == "Md€" else f"{w} millones de euros"
            add(match.start(), match.end(), "es_mag_euro", es_mag_eur)
        _es_ord_m = {1: "primero", 2: "segundo", 3: "tercero", 4: "cuarto", 5: "quinto", 6: "sexto", 7: "séptimo", 8: "octavo", 9: "noveno", 10: "décimo"}
        _es_ord_f = {1: "primera", 2: "segunda", 3: "tercera", 4: "cuarta", 5: "quinta", 6: "sexta", 7: "séptima", 8: "octava", 9: "novena", 10: "décima"}
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<n>[1-9]|10)\.?[ \t]*(?P<g>[ºª])(?![A-Za-z0-9_])", text):
            n_i = int(match["n"])
            word = _es_ord_m[n_i] if match["g"] == "º" else _es_ord_f[n_i]
            add(match.start(), match.end(), "es_ordinal", lambda w=word: w)
        for match in re.finditer(r"(?<![A-Za-z0-9_])24/7(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "es_24_7", lambda: "veinticuatro siete")
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<n>\d+(?:,\d+)?)[xX](?![A-Za-z0-9_])", text):
            if not has_explicit_math_context(text, match.start()):
                add(match.start(), match.end(), "es_multiplier", lambda m=match: _number(m["n"], "es", cfg) + " veces")
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<res>(?:2|4|8)K|(?:480|720|1080|1440|2160)[pPiI])[ \t]*@[ \t]*(?P<rate>\d+(?:[.,]\d+)?)[ \t]*(?P<ru>fps|FPS|Hz|hz)(?![A-Za-z0-9_])",
            text,
        ):
            def es_av(m=match):
                res = m["res"]
                res_s = _number(res[:-1], "es", cfg) + " " + res[-1].upper()
                ru_key = "fps" if m["ru"].lower() == "fps" else "Hz"
                return f"{res_s} a {_quantity(m['rate'], ru_key, 'es', cfg)}"
            add(match.start(), match.end(), "es_av_resolution", es_av)
    if language == "fr":
        # French 24h/24 and 7j/7 MUST run before _FORMULA_LIKE!
        for match in re.finditer(r"(?<![A-Za-z0-9_])24[ \t]*h/24(?![A-Za-z0-9_])", text, re.I):
            add(match.start(), match.end(), "fr_24h_24", lambda: "vingt-quatre heures sur vingt-quatre")
        for match in re.finditer(r"(?<![A-Za-z0-9_])7[ \t]*j/7(?![A-Za-z0-9_])", text, re.I):
            add(match.start(), match.end(), "fr_7j_7", lambda: "sept jours sur sept")
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<n>\d+(?:[.,]\d+)?)[ \t]*(?P<mag>Md€|M€)(?![A-Za-z0-9_])", text):
            def fr_mag_eur(m=match):
                w = _number(m["n"], "fr", cfg)
                return f"{w} milliards d'euros" if m["mag"] == "Md€" else f"{w} millions d'euros"
            add(match.start(), match.end(), "fr_mag_euro", fr_mag_eur)
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<n>[1-9]\d?)(?P<suf>er|re|ère|e|ème)(?![A-Za-z0-9_])", text):
            n_i = int(match["n"])
            suf = match["suf"]
            if n_i == 1 and suf == "er":
                add(match.start(), match.end(), "fr_ordinal", lambda: "premier")
            elif n_i == 1 and suf in ("re", "ère"):
                add(match.start(), match.end(), "fr_ordinal", lambda: "première")
            elif n_i >= 2 and suf in ("e", "ème"):
                add(match.start(), match.end(), "fr_ordinal", lambda v=n_i: _integer(v, "fr", to="ordinal"))
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<n>\d+(?:,\d+)?)[xX](?![A-Za-z0-9_])", text):
            if not has_explicit_math_context(text, match.start()):
                add(match.start(), match.end(), "fr_multiplier", lambda m=match: _number(m["n"], "fr", cfg) + " fois")
        _fr_bytes = {
            "Kio": "KiB", "Mio": "MiB", "Gio": "GiB", "Tio": "TiB",
            "Ko/s": "KB/s", "Mo/s": "MB/s", "Go/s": "GB/s", "To/s": "TB/s",
            "Ko": "KB", "Mo": "MB", "Go": "GB", "To": "TB",
        }
        _fr_bpat = "|".join(re.escape(k) for k in sorted(_fr_bytes, key=len, reverse=True))
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<n>" + _SPACE_GROUPED_NUM + r"|\d+(?:[.,]\d+)?)[ \t]*(?P<u>" + _fr_bpat + r")(?![A-Za-z0-9_/])", text):
            add(match.start(), match.end(), "fr_byte_unit",
                lambda m=match: _quantity(m["n"], _fr_bytes[m["u"]], "fr", cfg))
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<whole>\d{1,3}(?:[ \u00a0\u202f]\d{3})+)(?:,(?P<cents>\d{1,2}))?[ \t]*€", text):
            def fr_cur(m=match):
                w = _number(re.sub(r"[ \u00a0\u202f]", "", m["whole"]), "fr", cfg)
                if m["cents"] and int(m["cents"]) > 0:
                    return f"{w} euros {_number(str(int(m['cents'])), 'fr', cfg)}"
                return f"{w} euros"
            add(match.start(), match.end(), "fr_grouped_euro", fr_cur)
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<h1>\d{1,2})h(?P<m1>\d{2})[ \t]*[-–—][ \t]*(?P<h2>\d{1,2})h(?P<m2>\d{2})(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "fr_clock_range",
                lambda m=match: f"{_clock(m['h1'] + ':' + m['m1'], False, 'fr', cfg)} à {_clock(m['h2'] + ':' + m['m2'], False, 'fr', cfg)}")
    if language == "ru":
        for match in re.finditer(r"(?<![A-Za-z0-9_])24/7(?![A-Za-z0-9_])", text):
            add(match.start(), match.end(), "ru_24_7", lambda: "двадцать четыре на семь")
        for match in re.finditer(r"(?<![\w.])(?P<n>\d+(?:[.,]\d+)?)[ \t]*(?P<mag>млн|млрд|тыс\.?)[ \t]*(?P<cur>₽|\$|€)", text):
            def ru_mag_cur(m=match):
                n_raw = m["n"]
                w = _number(n_raw, "ru", cfg)
                is_dec = "," in n_raw or "." in n_raw
                mag = m["mag"].rstrip(".")
                if mag == "млн":
                    mw = "миллиона" if is_dec else _unit_form(["миллион", "миллиона", "миллионов"], n_raw, "ru")
                elif mag == "млрд":
                    mw = "миллиарда" if is_dec else _unit_form(["миллиард", "миллиарда", "миллиардов"], n_raw, "ru")
                else:
                    mw = "тысячи" if is_dec else _unit_form(["тысяча", "тысячи", "тысяч"], n_raw, "ru")
                cw = {"₽": "рублей", "$": "долларов", "€": "евро"}[m["cur"]]
                return f"{w} {mw} {cw}"
            add(match.start(), match.end(), "ru_mag_currency", ru_mag_cur)
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<whole>\d{1,3}(?:[ \u00a0\u202f]\d{3})+)(?:,(?P<cents>\d{1,2}))?[ \t]*(?P<cur>₽|€|\$)", text):
            def ru_cur(m=match):
                w_int = int(re.sub(r"[ \u00a0\u202f]", "", m["whole"]))
                w = _number(str(w_int), "ru", cfg)
                c = m["cur"]
                if c == "€":
                    unit_w = "евро"
                elif c == "$":
                    unit_w = "доллар" if w_int % 10 == 1 and w_int % 100 != 11 else ("доллара" if w_int % 10 in {2, 3, 4} and w_int % 100 not in {12, 13, 14} else "долларов")
                else:
                    unit_w = "рубль" if w_int % 10 == 1 and w_int % 100 != 11 else ("рубля" if w_int % 10 in {2, 3, 4} and w_int % 100 not in {12, 13, 14} else "рублей")
                if m["cents"] and int(m["cents"]) > 0:
                    c_int = int(m["cents"])
                    if c == "₽":
                        sub_w = "копейка" if c_int % 10 == 1 and c_int % 100 != 11 else ("копейки" if c_int % 10 in {2, 3, 4} and c_int % 100 not in {12, 13, 14} else "копеек")
                    else:
                        sub_w = "цент" if c_int % 10 == 1 and c_int % 100 != 11 else ("цента" if c_int % 10 in {2, 3, 4} and c_int % 100 not in {12, 13, 14} else "центов")
                    return f"{w} {unit_w} {_number(str(c_int), 'ru', cfg)} {sub_w}"
                return f"{w} {unit_w}"
            add(match.start(), match.end(), "ru_grouped_currency", ru_cur)
    if language in {"de", "fr", "es", "ru"}:
        _range_conn = {"de": " bis ", "fr": " à ", "es": " a ", "ru": " до "}[language]
        for match in re.finditer(
            r"(?<![A-Za-z0-9_:])(?P<t1>\d{1,2}:\d{2})[ \t]*[-–—][ \t]*(?P<t2>\d{1,2}:\d{2})(?P<uhr>[ \t]*Uhr\b)?(?![A-Za-z0-9_:])",
            text,
            re.I,
        ):
            add(match.start(), match.end(), f"{language}_clock_range",
                lambda m=match, conn=_range_conn: _clock(m["t1"], False, language, cfg) + conn + _clock(m["t2"], False, language, cfg))
    if language == "ja":
        date_number = r"(?:\d{1,2}|[一二三四五六七八九十]{1,3})"
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<month>" + date_number +
                                 r")月[ \t]*(?P<day>" + date_number + r")日(?!間|後|前|目|分)", text):
            prefix = text[max(0, match.start()-12):match.start()]
            year = re.search(r"(?<!\d)(\d{4})年[ \t]*$", prefix)
            def japanese_date(m=match, y=int(year[1]) if year else 2000):
                def value(raw):
                    return int(raw) if raw.isdecimal() else next(
                        (n for n in range(1, 32) if _ja_integer(n) == raw), 0)
                month, day = value(m["month"]), value(m["day"])
                date(y, month, day)
                return " " + _ja_month_day(month, day) + " "
            add(match.start(), match.end(), "japanese_month_day", japanese_date)
    # Protect complete unit-shaped identifiers before shared numeric rules can
    # claim just their numeric or single-letter prefix.
    if cfg.get("contextual_units"):
        for match in _unit_pattern(language).finditer(text):
            unit = cfg["unit_symbol_aliases"].get(match["u"], match["u"])
            prefix = text[max(0, match.start()-64):match.start()]
            if (unit in cfg["contextual_units"] and
                    (identifier_prefix.search(prefix) or re.search(
                        r"(?:" + _ALPHANUMERIC_CODE_CUES[language] + r")[ \t:：#=]*$", prefix, re.I))):
                add(match.start(), match.end(), "quantity_or_identifier_requires_context",
                    lambda m=match: m.group())
    if language == "zh":
        for match in _zh_magnitude_unit_pattern().finditer(text):
            unit = cfg["unit_symbol_aliases"].get(match["u"], match["u"])
            add(match.start(), match.end(), "magnitude_quantity",
                lambda m=match, u=unit: _join([
                    _number(m["n"], "zh", cfg) + m["mag"],
                    _unit_form(cfg["units"][u]["zh"], m["n"], "zh")], "zh"))
    for match in _IPV4.finditer(text):
        prefix = text[max(0, match.start()-48):match.start()]
        valid = all(int(part) <= 255 for part in match.group().split("."))
        cue = re.search(_IPV4_CUES[language] + r"[ \t:=：]*$", prefix, re.I)
        if valid and cue:
            cidr = re.match(r"/(?P<mask>\d{1,2})(?![A-Za-z0-9_])", text[match.end():])
            port = re.match(r":(?P<port>\d{2,5})(?![A-Za-z0-9_])", text[match.end():]) if (not cidr and language == "zh") else None
            end_ip = match.end() + (cidr.end() if cidr and int(cidr["mask"]) <= 32 else (port.end() if port else 0))
            mask_val = cidr["mask"] if cidr and int(cidr["mask"]) <= 32 else None
            port_val = port["port"] if port else None
            def render_ip(m=match, mv=mask_val, pv=port_val):
                out = (" " + cfg["operator_words"][language]["dot"] + " ").join(
                    _number(part, language, cfg)
                    if cfg.get("ipv4_octet_reading", {}).get(language) == "cardinal"
                    and not (len(part) > 1 and part.startswith("0"))
                    else _digits(part, language, cfg) for part in m.group().split("."))
                if mv is not None:
                    slash_w = cfg["literal_symbol_words"]["/"].get(language, "/")
                    out += " " + slash_w + " " + _number(mv, language, cfg)
                elif pv is not None:
                    out += " 冒号 " + _digits(pv, language, cfg)
                return out
            add(match.start(), end_ip, "ipv4", render_ip)
    if language in {"zh", "en"} and re.search(r"\d", text):
        def read_number(value, lang):
            return _number(value, lang.lower(), cfg)

        for start, end, spoken in find_vits2_numbers(text, language, read_number):
            if any(char.isdigit() for char in text[start:end]):
                add(start, end, "number_context", lambda value=spoken: value)
        if language == "zh" and re.search(r"[–—~～到至><≤≥≠℃℉]", text):
            # Claim whole ranges and comparisons before a lone unit can
            # consume their right-hand side.
            for start, end, spoken in find_vits2_measurements(text, language, read_number):
                if " 到 " in spoken or text[start] in _RELATIONS:
                    spoken = re.sub(r"(?<=[\u4e00-\u9fff]) +(?=[\u4e00-\u9fff])", "", spoken)
                    spoken = re.sub(r"百分之([正负])", r"\1百分之", spoken)
                    add(start, end, "measurement", lambda value=spoken: value)
    if language == "zh":
        for match in _ZH_MONTH_DAY.finditer(text):
            start, end = match.span()
            prefix = text[max(0, start-64):start]
            suffix_md = text[end:min(len(text), end+16)]
            if ((_ZH_DATE_LABEL.search(prefix) or _ZH_DATE_WEEKDAY.match(text, end)
                 or ("/" in match.group() and re.match(r"[ \t]*(?:截止|发布|上线|开始|结束|召开|举行|举办|开会|参会|汇报|评审|发版|交付|启用|生效|启动|到期|更新|之前|之后|以前|以后|当天|起|止)", suffix_md)))
                    and not identifier_prefix.search(prefix) and not _ZH_DECIMAL_LABEL.search(prefix)
                    and not has_explicit_math_context(text, start)):
                # Use a leap year to validate the fields of a yearless date.
                raw = "2000-" + re.sub(r"[./]", "-", match.group())
                add(start, end, "month_day", lambda: _date(raw, "zh", cfg).partition("年")[2])
    for match in _DATE_LIKE.finditer(text):
        add(match.start(), match.end(), "ambiguous_date_format", lambda m=match: m.group())
    if language in {"de", "es"}:
        for match in _unit_pattern(language).finditer(text):
            prefix = text[max(0, match.start()-64):match.start()]
            if (not re.fullmatch(r"[+\-−]?" + _EU_GROUPED_ANY, match["n"])
                    or match["u"] in {"KJ", "KM"} or identifier_prefix.search(prefix)
                    or re.search(r"\b(?:Raum|Zimmer)[ \t]*$", prefix, re.I)
                    or re.match(r"[/^²³]", text[match.end():])):
                continue
            unit = cfg["unit_symbol_aliases"].get(match["u"], match["u"])
            add(match.start(), match.end(), "quantity",
                lambda m=match, u=unit: _quantity(m["n"], u, language, cfg))
    for match in _DOTTED.finditer(text):
        if not overlaps(match.start(), match.end()):
            add(match.start(), match.end(), "ambiguous_dotted_identifier", lambda m=match: m.group())
    for match in _CLOCK.finditer(text):
        context = _context(text, match.start(), match.end())
        duration = any(re.search(r"(?<!\w)"+re.escape(cue)+r"(?!\w)", context) if cue.isascii() else cue in context for cue in cfg["duration_cues"][language])
        # Explicit immediate clock preposition/suffix (e.g. German "um 14:30 Uhr", French "à 14:30", Spanish "a las 14:30",
        # Russian "в 14:30", English "at 14:30", Chinese "上午 9:05") ALWAYS overrides a distant duration cue in the same sentence!
        imm_pre = text[max(0, match.start()-14):match.start()]
        imm_suf = text[match.end():min(len(text), match.end()+10)]
        if (re.search(r"(?:\b(?:um|à|a\s+las|at|в)|(?:上午|下午|凌晨|晚上|早上|中午|傍晚))[ \t]*$", imm_pre, re.I)
                or re.match(r"[ \t]*(?:Uhr\b|AM\b|PM\b|a\.m\.|p\.m\.|点)", imm_suf, re.I)):
            duration = False
        if not duration and any(re.search(r"(?<!\w)" + re.escape(cue) +
                                         (r"s?" if language == "en" else "") + r"(?!\w)", context)
                                if cue.isascii() else cue in context
                                for cue in cfg["ambiguous_clock_cues"][language]):
            add(match.start(), match.end(), "ambiguous_clock_or_offset", lambda m=match: m.group())
            continue
        end = match.end()
        if language == "th" and not duration:
            suffix = re.match(r"[ \t]*นาฬิกา", text[end:])
            if suffix:
                end += suffix.end()
        elif language == "de" and not duration:
            suffix = re.match(r"[ \t]*Uhr\b", text[end:], re.I)
            if suffix:
                end += suffix.end()
        add(match.start(), end, "duration" if duration else "clock", lambda m=match, d=duration: _clock(m.group(), d, language, cfg))
    if language == "fr":
        for match in _FR_CLOCK.finditer(text):
            prefix = re.split(r"[.!?;\n]", text[max(0, match.start()-64):match.start()])[-1]
            if any(re.search(r"(?<!\w)" + re.escape(cue) + r"(?!\w)", prefix, re.I)
                   for cue in cfg["duration_cues"]["fr"]):
                continue
            clock_prefix = re.search(r"(?<!\w)(?:à|de|entre|vers|dès|jusqu['’]à|horaire(?: est)?|heure(?: est)?)[ \t:]*$", prefix, re.I)
            coordinated_clock = (re.search(r"\b(?:et|ou)[ \t]*$", prefix, re.I)
                                 and _FR_CLOCK.search(prefix)
                                 and any(note.startswith("notation:french_clock:") for note in notes))
            if clock_prefix or coordinated_clock:
                add(match.start(), match.end(), "french_clock",
                    lambda m=match: _clock(m["h"] + ":" + m["m"], False, "fr", cfg))
    if language == "ja":
        for match in _JA_MINUTES.finditer(text):
            if text[:match.start()].rstrip(" \t").endswith(("+", "-", "−", "＋", "－")):
                continue
            add(match.start(), match.end(), "japanese_minutes",
                lambda m=match: _ja_minutes(int(m["n"])))
    formula_ranges = [(match.start(), match.end()) for match in formula_pattern.finditer(text)]
    if language == "fr":
        for match in _FR_METRE.finditer(text):
            prefix = re.split(r"[;!?\n]|(?<!\d)\.|\.(?!\d)", text[max(0, match.start()-64):match.start()])[-1]
            if (identifier_prefix.search(prefix) or
                    any(start < match.end() and match.start() < end for start, end in formula_ranges) or
                    not re.search(r"(?<!\w)(?:mesure(?:nt)?|longueur|largeur|hauteur|distance|passage|câble)(?!\w)", prefix, re.I)):
                continue
            add(match.start(), match.end(), "french_metres",
                lambda m=match: _join([_number(m["n"], "fr", cfg),
                    "mètre" if abs(Decimal(m["n"].replace("−", "-").replace(",", "."))) < 2
                    else "mètres"], "fr"))
    for match in _unit_pattern(language).finditer(text):
        unit = cfg["unit_symbol_aliases"].get(match["u"], match["u"])
        if language == "ru":
            unit = _RU_UNIT_ALIASES.get(unit, unit)
        contextual = cfg.get("contextual_units", {}).get(unit)
        if contextual:
            context = _context(text, match.start(), match.end())
            cues = contextual.get(language, ())
            has_cue = any(re.search(r"(?<!\w)" + re.escape(cue) + r"(?!\w)", context, re.I)
                          if cue.isascii() else cue.lower() in context for cue in cues)
            prefix = text[max(0, match.start()-64):match.start()]
            identifier = re.search(r"(?:" + _ALPHANUMERIC_CODE_CUES[language] +
                                   r")[ \t:：#=]*$", prefix, re.I)
            if (not has_cue or has_explicit_math_context(text, match.start()) or
                    identifier or identifier_prefix.search(prefix) or
                    text[match.end():].lstrip(" \t").startswith(tuple("=<>≤≥≠≈+−-×*/÷^"))):
                continue
        # Keep single-letter operands in algebra on the existing math path.
        if len(unit) == 1 and any(start <= match.start() and match.end() <= end for start, end in formula_ranges):
            continue
        compound = re.match(r"[/^²³][A-Za-z0-9µμ°℃²³^/().+\-−]*", text[match.end():])
        if compound:
            rate = re.match(r"/s(?![A-Za-z0-9_/^²³()+\-−×*÷=<>≤≥≠≈]|\.[A-Za-z0-9_])", text[match.end():])
            if (language == "en" and unit in {"Gb", "GB"} and rate and
                    not identifier_prefix.search(text[max(0, match.start()-64):match.start()]) and
                    not text[:match.start()].rstrip(" \t").endswith(tuple("=<>≤≥≠≈+-−×*÷^²³/")) and
                    not text[match.end()+rate.end():].lstrip(" \t").startswith(tuple("=<>≤≥≠≈+-−×*÷^²³/"))):
                end = match.end() + rate.end()
                spans[:] = [s for s in spans if not (match.start() <= s[0] and s[1] <= end and s[2] == text[s[0]:s[1]])]
                add(match.start(), end, "data_rate", lambda m=match, u=unit:
                    _quantity(m["n"], u, "en", cfg) + " per " + cfg["units"]["second"]["en"][0])
                continue
            end = match.end() + compound.end()
            # A suffix such as /s may already be protected as a path. Merge
            # only unchanged literals into this larger literal span.
            spans[:] = [s for s in spans if not (match.start() <= s[0] and s[1] <= end and s[2] == text[s[0]:s[1]])]
            add(match.start(), end, "unsupported_compound_unit", lambda m=match, e=end: text[m.start():e])
            continue
        prefix = text[max(0, match.start()-48):match.start()]
        if ((language in {"de", "es"} and re.fullmatch(r"[+\-−]?" + _EU_GROUPED_DECIMAL, match["n"])
             and identifier_prefix.search(prefix)) or
                any(re.search(r"(?<![A-Za-z0-9_])" + re.escape(cue) + r"[ \t:：#=\"'「]*$", prefix, re.I)
                    for cue in cfg.get("unit_identifier_cues", {}).get(language, []))):
            add(match.start(), match.end(), "quantity_or_identifier_requires_context", lambda m=match: m.group())
            continue
        context = _context(text, match.start(), match.end())
        if match["u"] in {"KJ", "KM"}:
            cues = cfg["unit_alias_context"][unit][language]
            if not any(cue in context for cue in cues):
                add(match.start(), match.end(), "ambiguous_nonstandard_unit", lambda m=match: m.group())
                continue
        genitive_decimal = (language == "ru" and unit == "%"
                            and re.fullmatch(r"\d+[.,]\d+", match["n"])
                            and (re.search(r"(?<!\w)до[ \t]+$", prefix, re.I)
                                 or (re.search(r"(?<!\w)с[ \t]+$", prefix, re.I)
                                     and re.search(r"(?<!\w)до[ \t]+[+\-−]?" +
                                                   _COMMA_NUM + r"[ \t]*[%％]",
                                                   re.split(r"[;；。!?？！\n]|(?<!\d)\.|\.(?!\d)",
                                                            text[match.end():], 1)[0], re.I))))
        add(match.start(), match.end(), "quantity",
            lambda m=match, u=unit, g=bool(genitive_decimal): _quantity(m["n"], u, language, cfg, g))

    if language in {"en", "zh"}:
        for match in _EN_GROUPED.finditer(text):
            prefix = text[max(0, match.start()-64):match.start()]
            add(match.start(), match.end(), f"{language}_grouped_number",
                lambda m=match, p=prefix: _digits(m["n"].replace(",", ""), language, cfg)
                if m["n"][0].isdigit() and identifier_prefix.search(p)
                else _number(m["n"].replace(",", ""), language, cfg))

    if language in {"fr", "es", "ru"}:
        for match in _SPACE_GROUPED.finditer(text):
            if any(start < match.end() and match.start() < end for start, end in formula_ranges):
                continue
            value = re.sub(r"[ \u00a0\u202f]", "", match["n"])
            prefix = text[max(0, match.start()-64):match.start()]
            add(match.start(), match.end(), "space_grouped_number",
                lambda v=value, p=prefix: _digits(v, language, cfg)
                if v.isdigit() and identifier_prefix.search(p) else _number(v, language, cfg))
    if language in {"de", "es"}:
        for match in re.finditer(r"(?<![A-Za-z0-9_.,])(?P<n>[+\-−]?" + _EU_GROUPED_ANY + r")(?![A-Za-z0-9_]|[.,]\d)", text):
            prefix = text[max(0, match.start()-64):match.start()]
            if (any(start < match.end() and match.start() < end for start, end in formula_ranges)
                    or identifier_prefix.search(prefix)
                    or re.search(r"\b(?:Raum|Zimmer|version|versión|ver\.?)[ \t]*$", prefix, re.I)):
                continue
            add(match.start(), match.end(), "eu_grouped_number",
                lambda v=match["n"]: _number(v, language, cfg))

    code_prefix = re.compile(r"(?:" + _ALPHANUMERIC_CODE_CUES[language] +
                             r")[ \t:：#=]*$", re.I)
    for match in re.finditer(r"√[ \t]*[A-Za-z0-9]+(?![A-Za-z0-9_])", text):
        if code_prefix.search(text[max(0, match.start()-64):match.start()]):
            add(match.start(), match.end(), "quantity_or_identifier_requires_context", lambda m=match: m.group())
    mantissa = r"\d+(?:[.,]\d+)?" if language in _COMMA_LANGUAGES else r"\d+(?:\.\d+)?"
    scientific = re.compile(r"(?<![A-Za-z0-9_.,])(?P<n>[+\-−]?" + mantissa +
                            r"[eE][+\-]?\d{1,3})(?![A-Za-z0-9_]|\.\d|,\d)")
    for match in scientific.finditer(text):
        prefix = text[max(0, match.start()-64):match.start()]
        suffix = text[match.end():].lstrip(" \t")
        if (identifier_prefix.search(prefix) or code_prefix.search(prefix) or
                re.search(r"(?:version|versión|versione|バージョン|版本|версия|เวอร์ชัน)[ \t:：]*$", prefix, re.I) or
                re.search(r"(?:√|\b(?:f|g|h|sin|cos|tan|log|ln|sqrt))[ \t]*\([ \t]*$", prefix, re.I) or
                prefix.rstrip(" \t").endswith(tuple("=<>≤≥≠≈+−-×*/÷^")) or
                suffix.startswith(tuple("=<>≤≥≠≈+−-×*/÷^"))):
            continue
        add(match.start(), match.end(), "scientific_number",
            lambda value=match["n"]: _number(value, language, cfg))
    for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<letter>[A-Za-z])-(?P<digits>\d+)(?P<suffix>[A-Za-z]?)(?![A-Za-z0-9_]|\.\d)", text):
        prefix = text[max(0, match.start()-64):match.start()]
        if code_prefix.search(prefix):
            add(match.start(), match.end(), "alphanumeric_code", lambda m=match: _join([
                cfg["letters"][language][m["letter"].lower()], cfg["operator_words"][language]["dash"],
                _digits(m["digits"], language, cfg),
                *([cfg["letters"][language][m["suffix"].lower()]] if m["suffix"] else [])], language))
    if language == "zh":
        # Standalone key=value numeric assignments (e.g. batch_size = 32, max_tokens = 4096, top_p = 0.9) BEFORE math!
        # Strictly requires a letter/underscore in the key (never pure digits like "10" in "2^10 = 1024",
        # and never fractions/powers/units like "MSE = 1/n" or "MTBF = 1,250h"!).
        for match in re.finditer(r"(?<=[A-Za-z_][A-Za-z0-9_])[ \t]*=[ \t]*(?P<v>[+\-−]?(?:" + _EN_GROUPED_NUM + "|" + _NUM + r"))(?![A-Za-z0-9_.,/^×*÷²³])", text):
            add(match.start(), match.end(), "chinese_kv_number",
                lambda m=match: " 等于 " + _number(m["v"].replace(",", ""), "zh", cfg))
        # Short lowercase time units in zh (30s -> 三十秒, 12h -> 十二小时, 1.5h -> 一点五小时, 1,250h -> 一千二百五十小时),
        # running AFTER standard units (m/s, km/h) and lexical_spans (T-10s, T+2h), and BEFORE _FORMULA_LIKE (so MTTR = 1.5h works!).
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.,/+\-])(?P<n>" + _EN_GROUPED_NUM + "|" + _NUM + r")[ \t]*(?P<u>s|h)(?![A-Za-z0-9_/])",
            text,
        ):
            prefix = text[max(0, match.start() - 24):match.start()]
            near = text[max(0, match.start() - 2):min(len(text), match.end() + 2)]
            if (re.search(r"[+\-−×·*/÷^²³√]", near)
                    or identifier_prefix.search(prefix)
                    or re.search(r"(?:iPhone|iPad|Galaxy|Pixel|Mate|Nova|Note)[ \t]*$", prefix, re.I)):
                continue
            add(match.start(), match.end(), "chinese_short_time_unit",
                lambda m=match: _number(m["n"].replace(",", ""), "zh", cfg) + ("秒" if m["u"] == "s" else "小时"))

    for match in _AMBIGUOUS_PAIR.finditer(text):
        context = _context(text, match.start(), match.end())
        if not any(cue in context for cue in cfg["math_cues"][language]) and not any(op in context for op in "=<>≤≥≠≈×÷√^²³"):
            add(match.start(), match.end(), "ambiguous_fraction_or_identifier", lambda m=match: m.group())

    # Claim a complete equation/power before looking for smaller expressions.
    # Otherwise an unsupported lhs/body could leave a perfectly parseable tail
    # (e.g. -3 or r²) that would silently change only part of the source formula.
    for match in formula_pattern.finditer(text):
        start, end = match.start(), match.end()
        while end > start and text[end-1] in ("., \t" if language in _COMMA_LANGUAGES else ". \t"):
            end -= 1
        if language == "en" and text[:start].rstrip(" \t").endswith(("^", "²", "³", "(")):
            continue
        if overlaps(start, end):
            continue
        raw = text[start:end]
        leadin = re.match(r"([A-Za-z]+)[ \t]+(?=[+\-−(0-9])", raw) if language == "en" else None
        if leadin and (len(leadin[1]) > 3 or leadin[1].lower() in _EN_MATH_COPULAS):
            # Parse the following expression, not a verb such as "solve" or "is".
            start += leadin.end()
            expression = formula_pattern.match(text, start)
            if expression is None:
                continue
            end = expression.end()
            while end > start and text[end-1] in ". \t":
                end -= 1
            if overlaps(start, end):
                continue
            raw = text[start:end]
        mathematical = any(op in raw for op in "=<>≤≥≠≈^²³×·*/÷√∛±½¼¾⅓⅔!") or any(
            cue in _context(text, start, end) for cue in cfg["math_cues"][language])
        parsed = raw.replace("‑", "-") if mathematical else raw
        matches = list(token_pattern.finditer(parsed))
        values = [m.group().replace(",", ".") if language in _COMMA_LANGUAGES else m.group() for m in matches]
        covered = token_pattern.sub("", parsed).strip()
        strong = any(v in _RELATIONS or v in {"^", "²", "³", "×", "·", "*", "÷", "√", "∛", "±", "!"} for v in values)
        strong |= any(v.lower() in {"sin", "cos", "tan", "cot", "csc", "sec", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "log", "ln", "sqrt"} or re.fullmatch(r"log[₀-₉]+", v.lower()) for v in values)
        strong |= bool(re.fullmatch(r"[A-Za-z][ \t]*\+[ \t]*[A-Za-z]", parsed))
        strong |= any(v.isdigit() or v in _VULGAR_FRAC_ZH or (language in _COMMA_LANGUAGES and re.fullmatch(_NUM, v)) for v in values) and any(v in {"+", "-", "−", "±", "/"} for v in values)
        strong |= any("e" in v.lower() and re.fullmatch(_NUM, v) for v in values) and any(v in {"+", "-", "−"} for v in values)
        strong |= any(cue in _context(text, start, end) for cue in cfg["math_cues"][language])
        try:
            if covered or not strong:
                raise ValueError("unclassified expression")
            node = _MathParser(values).parse()
        except ValueError:
            # Never swallow snake_case code assignments (CUDA_VISIBLE_DEVICES=0,1, kv_cache_dtype=fp8) or matrix/stats calls (det(A) ≠ 0, rank(A) = 3) as unsupported_formula!
            if ("_" in raw and "=" in raw) or re.search(r"\b(?:det|tr|rank|Var|Cov|Std|argmax|argmin)\s*\(", raw):
                continue
            # Handle code/command wrappers around a valid math formula, e.g. print(y = 2x - 3):
            # parse the inner formula directly rather than swallowing the whole call as unsupported_formula.
            _wrap_m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]{1,20}[ \t]*\()([^()]+)(\))", parsed)
            if _wrap_m:
                _inner_raw = _wrap_m.group(2)
                _inner_vals = [
                    m.group().replace(",", ".") if language in _COMMA_LANGUAGES else m.group()
                    for m in token_pattern.finditer(_inner_raw)
                ]
                if not token_pattern.sub("", _inner_raw).strip() and _inner_vals:
                    try:
                        _inner_node = _MathParser(_inner_vals).parse()
                    except ValueError:
                        _inner_node = None
                    if _inner_node is not None:
                        _in_start = start + len(_wrap_m.group(1))
                        _in_end = end - len(_wrap_m.group(3))
                        add(_in_start, _in_end, "math", lambda node=_inner_node: _speak_math(node, language, cfg))
                        continue
            # Do not swallow an unbalanced paren fragment (e.g. "Q) ≤ 0.02" or "B) = P(B") or a dangling binary-op fragment
            # before a pre-converted Chinese term (e.g. "w = w - η ×" before "偏 L 比偏 W")!
            _bal, _unbal = 0, False
            for _ch in raw:
                if _ch == "(":
                    _bal += 1
                elif _ch == ")":
                    _bal -= 1
                    if _bal < 0:
                        _unbal = True
                        break
            if (_unbal or _bal != 0) and not any(op in raw for op in "+^²³"):
                continue
            if raw.rstrip().endswith(("×", "*", "·", "/", "÷", "-", "−", "+", "=")):
                continue
            # Read an explicit plus without claiming the unknown expression parsed.
            add(start, end, "unsupported_formula", lambda raw=raw: raw.replace(
                "+", " " + cfg["operator_words"][language]["plus"] + " "))
        else:
            add(start, end, "math", lambda node=node: _speak_math(node, language, cfg))

    # Search only bounded token runs.  Only explicit numeric/pi coefficients
    # may imply multiplication; group nodes retain the source formula scope.
    tokens = list(token_pattern.finditer(text))
    for first, token in enumerate(tokens):
        if overlaps(token.start(), token.end()):
            continue
        if (language == "en" and token.group().lower() in _EN_MATH_COPULAS and
                re.match(r"[ \t]+[+\-−(0-9]", text[token.end():])):
            continue
        best = None
        for last in range(first + 1, min(first + 40, len(tokens))):
            end_token = tokens[last]
            if text[tokens[last-1].end():end_token.start()].strip() or overlaps(end_token.start(), end_token.end()):
                break
            values = [t.group().replace(",", ".") if language in _COMMA_LANGUAGES else t.group() for t in tokens[first:last+1]]
            if not any(v in _RELATIONS or v in {"^", "²", "³", "+", "-", "−", "±", "×", "·", "*", "÷", "/", "√"} for v in values):
                continue
            # A bare a-b or 3/4 is also a label/date/fraction: require context.
            strong = any(v in _RELATIONS or v in {"^", "²", "³", "×", "·", "*", "÷", "√", "±"} for v in values)
            strong |= any(v.lower() in {"sin", "cos", "tan", "cot", "csc", "sec", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "log", "ln", "sqrt"} for v in values)
            strong |= any(v.isdigit() or v in _VULGAR_FRAC_ZH or (language in _COMMA_LANGUAGES and re.fullmatch(_NUM, v)) for v in values) and any(v in {"+", "-", "−", "±"} for v in values)
            strong |= any("e" in v.lower() and re.fullmatch(_NUM, v) for v in values) and any(v in {"+", "-", "−"} for v in values)
            strong |= any(cue in _context(text, token.start(), end_token.end()) for cue in cfg["math_cues"][language])
            if not strong:
                continue
            try:
                node = _MathParser(values).parse()
            except ValueError:
                continue
            # A final period is punctuation; .digits/.name still continues an
            # identifier.  Never accept a prefix before a remaining exponent,
            # bracket or operator (in particular the c before c² at sentence end).
            start, end = token.start(), end_token.end()
            if (start and re.match(r"[A-Za-z0-9_.(]", text[start-1])) or re.match(r"[A-Za-z0-9_)]|\.[A-Za-z0-9_]|[ \t]*[+\-−‑×·*/÷^²³=<>≤≥≠≈]", text[end:]):
                continue
            best = (end, node)
        if best:
            end, node = best
            add(token.start(), end, "math", lambda node=node: _speak_math(node, language, cfg))
    if language in {"en", "zh"}:
        for match in re.finditer(r"(?<![A-Za-z0-9_./+\-−)}\]])(?P<sign>[+\-−])" + (r"[ \t]*" if language == "en" else r"") + r"(?P<n>" +
                                 _NUM + r")(?![A-Za-z0-9_%％℃℉°μµΩ]|\.[A-Za-z0-9_])", text):
            if identifier_prefix.search(text[max(0, match.start()-64):match.start()]):
                continue
            if has_explicit_math_context(text, match.start()) or re.search(r"[A-Za-z0-9)π}\]]\s*$", text[:match.start()]):
                continue
            add(match.start(), match.end(), "signed_number",
                lambda m=match: _number(m["sign"] + m["n"], language, cfg))
    numbers = list(number_pattern.finditer(text))
    if language in _COMMA_LANGUAGES:
        # Two commas identify an ambiguous list, not a single decimal. Retain
        # the existing independent-number readings, including leading-zero rules.
        lists = [match.span() for match in re.finditer(r"\d+(?:,\d+){2,}", text)]
        numbers.extend(match for match in _NUMBER.finditer(text)
                       if any(start <= match.start() and match.end() <= end for start, end in lists))
        numbers.sort(key=lambda match: match.start())
    for match in numbers:
        prefix = text[max(0, match.start()-64):match.start()]
        phone = language == "zh" and re.fullmatch(r"\d{7,15}", match.group()) and re.search(
            r"(?:联系电话|电话号码|手机号码|手机号|电话)(?:为|是)?[ \t:：]*$", prefix)
        order = (language in _ORDER_CUES and re.fullmatch(r"\d{10,}", match.group()) and
                 re.search(r"(?<![A-Za-z0-9_])(?:" + _ORDER_CUES[language] +
                           r")[ \t:：#=]*$", prefix, re.I) and
                 not re.match(r"[ \t]*(?:元|万元|亿元|€|\$|euros?\b|dólares?\b|dollars?\b)",
                              text[match.end():], re.I))
        zero_code = (language in _LEADING_ZERO_CODE_CUES and re.fullmatch(r"0\d+", match.group()) and
                     re.search(r"(?<![A-Za-z0-9_])(?:" + _LEADING_ZERO_CODE_CUES[language] +
                               r")[ \t:：#=]*$", prefix, re.I))
        if language not in _COMMA_LANGUAGES and re.search(r"\d,$", prefix) and text[match.end():].startswith("."):
            # Preserve an unsupported comma-number fragment rather than just its tail.
            add(match.start(), match.end(), "ambiguous_comma_fragment", lambda m=match: m.group())
        elif match.group().isdigit() and (phone or order or zero_code or identifier_prefix.search(prefix)):
            add(match.start(), match.end(), "identifier_digits", lambda m=match: _digits(m.group(), language, cfg))
        elif (language == "de" and re.fullmatch(r"\d+\.\d+", match.group())
              and re.search(r"\b(?:Raum|Zimmer)[ \t]*$", prefix, re.I)):
            def room_number(m=match):
                whole, fraction = m.group().split(".")
                floor = _digits(whole, language, cfg) if whole.startswith("0") else _number(whole, language, cfg)
                return " ".join([floor, cfg["literal_symbol_words"]["."][language], _digits(fraction, language, cfg)])
            add(match.start(), match.end(), "room_number", room_number)
        elif (language == "zh" and re.fullmatch(r"[1-9]\d{3}", match.group())
              and re.match(r"[ \t]*年", text[match.end():])
              and not re.search(r"(?:[+\-−=<>≤≥≠≈×*/^]|负|正)[ \t]*$", prefix)
              and (re.match(r"[ \t]*年[ \t]*\d{1,2}月", text[match.end():])
                   or (not re.search(r"(?:每|隔|持续|运行|历时|历经|经过|累计|长达|为期|"
                                     r"周期|寿命|保修|服役|使用|已有)(?:了|为)?[ \t]*(?:约|近)?[ \t]*$", prefix)
                       and not re.match(r"[ \t]*年(?:期|率|整|历史|之久|左右|以上|以内|一遇|[/^²³])",
                                        text[match.end():])))):
            # Calendar years use digit readings; elapsed years remain quantities.
            add(match.start(), match.end(), "calendar_year",
                lambda m=match: _digits(m.group(), language, cfg))
        elif len(match.group()) > 1 and match.group().startswith("0") and match.group()[1].isdigit():
            if language == "en" and re.search(r"\bcode[ \t:#=]*$", prefix, re.I):
                add(match.start(), match.end(), "identifier_digits",
                    lambda m=match: _digits(m.group(), language, cfg))
            elif language == "zh" and re.search(r"0\d[ \t]*[/、,，][ \t]*$", prefix):
                add(match.start(), match.end(), "chinese_paired_zero_code",
                    lambda m=match: _digits(m.group(), language, cfg))
            else:
                add(match.start(), match.end(), "ambiguous_leading_zero_number", lambda m=match: m.group())
        else:
            def cardinal(m=match):
                if language == "ru" and m.group().isdigit() and re.search(r"%[ \t]+от[ \t]+$", text[:m.start()]):
                    return _integer(int(m.group()), language, case="g")
                return _number(m.group(), language, cfg)
            add(match.start(), match.end(), "number", cardinal)
    # These operators can occur outside an equation, e.g. AI Agent＋平台 or
    # ±0.5℃. Protected addresses and already-rendered expressions stay intact.
    for match in re.finditer(r"[＋±×÷−]|(?<![A-Za-z0-9_])\+(?![A-Za-z0-9_])", text):
        key = {"±": "pm", "×": "times", "÷": "divide", "−": "minus"}.get(match.group(), "plus")
        lead = "" if (match.start() == 0 or text[match.start() - 1] in " \t") else " "
        trail = "" if (match.end() == len(text) or text[match.end()] in " \t" or (language == "zh" and key == "pm")) else " "
        add(match.start(), match.end(), "operator",
            lambda key=key, l=lead, t=trail: l + cfg["operator_words"][language][key] + t)
    if language == "en":
        for match in re.finditer(r">=|<=|!=|[≥≤≠≈]|(?<![<>/=!])[<>](?![<>=/])", text):
            if re.match(r"[ \t]*[+\-−]?\d", text[match.end():]):
                key = _RELATIONS[match.group()]
                lead = "" if (match.start() == 0 or text[match.start() - 1] in " \t") else " "
                trail = "" if (match.end() == len(text) or text[match.end()] in " \t") else " "
                add(match.start(), match.end(), "en_relation",
                    lambda key=key, l=lead, t=trail: l + cfg["operator_words"]["en"][key] + t)
        # Fallback English trig & hyperbolic function names when argument already claimed by unit (e.g. sin(30°), csc(30°))
        _en_trig = {
            "sin": "sine", "cos": "cosine", "tan": "tangent", "cot": "cotangent",
            "csc": "cosecant", "sec": "secant",
            "arcsin": "arc sine", "arccos": "arc cosine", "arctan": "arc tangent",
            "sinh": "hyperbolic sine", "cosh": "hyperbolic cosine", "tanh": "hyperbolic tangent",
        }
        for match in re.finditer(r"(?<![A-Za-z0-9_])(arcsin|arccos|arctan|sinh|cosh|tanh|sin|cos|tan|cot|csc|sec)(?=[ \t]*\()", text):
            add(match.start(), match.end(), "en_trig_fn", lambda fn=match.group(1): _en_trig[fn])
        # Fallback English superscripts on variables (x² -> X squared, x³ -> X cubed)
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<v>[A-Za-z])(?P<sup>[²³])", text):
            add(match.start(), match.end(), "en_sup_var",
                lambda m=match: m["v"].upper() + (" squared" if m["sup"] == "²" else " cubed"))
    if language == "zh":
        # Chinese multiplier (3.5x -> 三点五倍, 10x -> 十倍) AFTER math parsing so 3x in f(x)=x³-3x² and sin(2x) NEVER misfire!
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?<!0)(?P<n>(?:[1-9]\d*|\d+\.\d+))[xX](?![A-Za-z0-9_²³^)])", text):
            clause_m = re.split(r"[，,。；;！？!\n]", text[:match.start()])[-1]
            if not re.search(r"[=<>≤≥≠≈^²³]|等于|sin\(|cos\(|tan\(|f\(|多项式|恒等式|方程|公式", clause_m):
                add(match.start(), match.end(), "chinese_multiplier",
                    lambda m=match: _number(m["n"], "zh", cfg) + "倍")
        # V4-ported leading-dot decimals in zh (e.g. ".5" -> "零点五", ".25" -> "零点二五")
        for match in re.finditer(r"(?<![A-Za-z0-9_.])\.(?P<d>\d+)(?![A-Za-z0-9_.])", text):
            add(match.start(), match.end(), "chinese_leading_dot_decimal",
                lambda m=match: "零点" + _digits(m["d"], "zh", cfg))
        # V4-ported unknown alphanumeric hardware/chip/model fallback in zh (e.g. RK3588, ESP32, STM32, SHT30, M4, T4, X100).
        # Runs AFTER lexical_spans, URLs/paths, versions, dates, units, scientific, tickets, routes, and math!
        for match in re.finditer(
            r"(?<![A-Za-z0-9_.])(?P<pre>[A-Z]{1,5})(?P<num>\d{1,5})(?P<suf>[A-Z]{0,2})(?![A-Za-z0-9_.]|\.\d)",
            text,
        ):
            pre, num, suf = match["pre"], match["num"], match["suf"]
            if len(pre) == 1 and (
                has_explicit_math_context(text, match.start())
                or re.search(r"[=<>≤≥≠≈+×÷^]", _context(text, match.start(), match.end()))
            ):
                continue
            def zh_unknown_alnum(pre=pre, num=num, suf=suf):
                pre_s = " ".join(pre) if len(pre) <= 3 else pre
                if len(num) == 1:
                    num_s = _number(num, "zh", cfg)
                elif len(num) == 3 and num.endswith("00") and num[0] != "0":
                    num_s = _number(num, "zh", cfg)
                else:
                    num_s = _digits(num, "zh", cfg)
                suf_s = (" " + " ".join(suf)) if suf else ""
                return f"{pre_s} {num_s}{suf_s}"
            add(match.start(), match.end(), "chinese_unknown_alphanumeric", zh_unknown_alnum)
        # Standalone comparison operators before numbers/units/variables (ASCII >= <= != and Unicode ≥ ≤ ≠ ≈ < > =).
        for match in re.finditer(r">=|<=|!=|[≥≤≠≈]|(?<![<>/=!])[<>=](?![<>=/])", text):
            sym = match.group()
            if sym in "<>=" and not (
                re.match(r"[ \t]*[+\-−]?\d", text[match.end():])
                or re.search(r"[" + _GREEK_CHARS + r"A-Za-z\u4e00-\u9fff)][ \t]*$", text[:match.start()])
            ):
                continue
            key = _RELATIONS[sym]
            add(match.start(), match.end(), "chinese_relation",
                lambda key=key: cfg["operator_words"]["zh"][key])
        # Extended math/logic/geometry/arrow/doc symbols in zh (zero OOV!)
        _zh_ext_sym = {
            "∇": "梯度", "∞": "无穷大", "∈": "属于", "∉": "不属于",
            "⊂": "真包含于", "⊆": "包含于", "∩": "交", "∪": "并",
            "∀": "对任意", "∃": "存在", "∅": "空集",
            "≪": "远小于", "≫": "远大于", "∝": "正比于",
            "⊥": "垂直于", "∥": "平行于", "≅": "全等于", "∽": "相似于",
            "⇒": "推导出", "⇔": "等价于", "←": "来自", "↔": "双向",
        }
        for match in re.finditer("[" + "".join(re.escape(k) for k in _zh_ext_sym) + "]", text):
            ch = match.group()
            add(match.start(), match.end(), "chinese_ext_math_sym", lambda ch=ch: " " + _zh_ext_sym[ch] + " ")
        for match in re.finditer(r"≡", text):
            is_mod = bool(re.search(r"\bmod\b", text[match.end():match.end() + 24]))
            add(match.start(), match.end(), "chinese_equiv", lambda m=is_mod: " 同余于 " if m else " 恒等于 ")
        # Leading approximation tilde before number (~50%, ~100 -> 约百分之五十, 约一百)
        for match in re.finditer(r"(?<![A-Za-z0-9_])~(?=[ \t]*\d)", text):
            add(match.start(), match.end(), "chinese_approx_tilde", lambda: "约")
        # Standalone algebraic coefficient+variable in math context (e.g. dy/dx = 2x -> 二 X, 4ac -> 四 A C)
        _zh_cv_skip = {"ms", "km", "kg", "cm", "mm", "nm", "mg", "ns", "ps", "fs", "px", "pt", "Hz", "Pa", "dB", "Wh", "Ah", "Bq", "Gy", "Sv", "Wb", "Gs", "kW", "MW", "GW", "TW", "mW", "kV", "mV", "kA", "mA", "kJ", "MJ", "kN", "GB", "MB", "KB", "TB", "PB", "EB", "ZB", "kt", "cd", "lm", "lx"}
        for match in re.finditer(r"(?<![A-Za-z0-9_.])(?P<c>\d+(?:\.\d+)?)(?P<v>[A-Za-z]{1,2})(?![A-Za-z0-9_])", text):
            if match["v"] in _zh_cv_skip:
                continue
            if re.search(r"=|等于|导数|方程|判别式|公式|函数", _context(text, match.start(), match.end())):
                if len(match["v"]) == 1 or match["v"].islower():
                    add(match.start(), match.end(), "chinese_coeff_var",
                        lambda m=match: _number(m["c"], "zh", cfg) + " " + " ".join(m["v"].upper()))
        # Standalone Greek math/physics letters (including π) not already consumed by units (μg/μm/Ω) or math.
        for match in re.finditer(r"[" + _GREEK_CHARS + r"π]", text):
            ch = match.group()
            add(match.start(), match.end(), "chinese_greek_letter",
                lambda ch=ch: "派" if ch == "π" else _GREEK_ZH[ch])
        # Standalone subscripted variables (v₁ -> V 一, yᵢ -> Y I), chemical subscripts (2H₂ -> 二 H 二), standalone variable powers (b² -> B的平方), trig/hyperbolic fallbacks (sin(30°), csc(30°)), bare caret powers (e^x), math dot (· -> 乘以)
        _zh_trig = {
            "sin": "正弦", "cos": "余弦", "tan": "正切", "cot": "余切",
            "csc": "余割", "sec": "正割",
            "arcsin": "反正弦", "arccos": "反余弦", "arctan": "反正切",
            "sinh": "双曲正弦", "cosh": "双曲余弦", "tanh": "双曲正切",
        }
        for match in re.finditer(r"(?<![A-Za-z0-9_])(arcsin|arccos|arctan|sinh|cosh|tanh|sin|cos|tan|cot|csc|sec)(?=[ \t]*\()", text):
            add(match.start(), match.end(), "chinese_trig_fn", lambda fn=match.group(1): _zh_trig[fn])
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])(?P<base>[A-Za-zπ]|\d+)\^(?:\((?P<e1>[+\-−]?[A-Za-z0-9π]+)\)|(?P<e2>[+\-−]?[A-Za-z0-9π]+))",
            text,
        ):
            def zh_bare_pow(m=match):
                b = "派" if m["base"] == "π" else (_number(m["base"], "zh", cfg) if m["base"].isdigit() else m["base"].upper())
                er = m["e1"] or m["e2"]
                neg = ""
                if er.startswith(("-", "−")):
                    neg, er = "负", er[1:]
                elif er.startswith("+"):
                    er = er[1:]
                es = neg + ("派" if er == "π" else (_number(er, "zh", cfg) if er.isdigit() else " ".join(c.upper() for c in er)))
                return _power(b, es, "zh", cfg)
            add(match.start(), match.end(), "chinese_bare_caret_power", zh_bare_pow)
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<v>[A-Za-zπ])(?P<sup>[²³])", text):
            add(match.start(), match.end(), "chinese_sup_var",
                lambda m=match: ("派" if m["v"] == "π" else m["v"].upper()) + ("的平方" if m["sup"] == "²" else "的立方"))
        for match in re.finditer(r"(?<=[A-Za-z0-9)π])·(?=[A-Za-z0-9(π])", text):
            add(match.start(), match.end(), "chinese_math_cdot", lambda: " 乘以 ")
        for match in re.finditer(r"(?<=[A-Za-z0-9)])/(?=\()", text):
            clause_d = re.split(r"[，,。；;！？!\n]", text[:match.start()])[-1]
            if "=" in clause_d or "等于" in clause_d:
                add(match.start(), match.end(), "chinese_math_div_paren", lambda: " 除以 ")
        # Stoichiometric chemical formulas with leading digit (2H₂ -> 二 H 二, 2H₂O -> 二 H 二 O, 4NH₃ -> 四 N H 三)
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<coef>\d+)(?P<chem>(?:[A-Z][a-z]?[₀-₉]*)+)(?![A-Za-z0-9_])", text):
            if any(c in "₀₁₂₃₄₅₆₇₈₉" for c in match["chem"]):
                def zh_chem_stoich(m=match):
                    out = [_number(m["coef"], "zh", cfg)]
                    for tok in re.findall(r"[A-Z][a-z]?|[₀-₉]+", m["chem"]):
                        if tok[0] in "₀₁₂₃₄₅₆₇₈₉":
                            out.append(_number(tok.translate(_SUBSCRIPT_MAP), "zh", cfg))
                        else:
                            out.append(" ".join(tok.upper()))
                    return " ".join(out)
                add(match.start(), match.end(), "chinese_chem_stoich", zh_chem_stoich)
        for match in re.finditer(r"(?<![A-Za-z0-9_])(?P<var>[A-Za-zŷ])(?P<sub>[₀-₉ᵢⱼₖₙ]+)(?![A-Za-z0-9_])", text):
            def zh_sub_var(m=match):
                v = _HAT_VAR_ZH.get(m["var"], m["var"].upper())
                sr = m["sub"]
                if all(c in "₀₁₂₃₄₅₆₇₈₉" for c in sr):
                    sd = sr.translate(_SUBSCRIPT_MAP)
                    ss = _digits(sd, "zh", cfg) if len(sd) > 1 else _number(sd, "zh", cfg)
                else:
                    ss = " ".join(
                        _SUBSCRIPT_LETTER[c] if c in _SUBSCRIPT_LETTER else _number(c.translate(_SUBSCRIPT_MAP), "zh", cfg)
                        for c in sr
                    )
                return v + " " + ss
            add(match.start(), match.end(), "chinese_subscript_var", zh_sub_var)
        for match in re.finditer(r"[½¼¾⅓⅔]", text):
            add(match.start(), match.end(), "chinese_vulgar_frac", lambda ch=match.group(): _VULGAR_FRAC_ZH[ch])
        for match in re.finditer(r"ŷ", text):
            add(match.start(), match.end(), "chinese_hat_var", lambda: "Y帽")
        for match in re.finditer(r"(?<![A-Za-z0-9_])-(?=[ \t]*[∑∫∏√])", text):
            add(match.start(), match.end(), "chinese_neg_operator", lambda: "负")
        for match in re.finditer(r"[ \t]+-[ \t]+", text):
            clause = re.split(r"[，,。；;！？!\n]", text[:match.start()])[-1]
            if "=" in clause or "等于" in clause:
                add(match.start(), match.end(), "chinese_sub_operator", lambda: " 减 ")
    result, cursor = [], 0
    for start, end, spoken in sorted(spans):
        result.extend((text[cursor:start], spoken))
        cursor = end
    result.append(text[cursor:])
    return "".join(result), notes


LANGUAGES = ("zh", "en", "ja", "ru", "de", "fr", "es", "th")
_VOWEL_ONSETS = frozenset("AIOQWYaeiouyæɑɒɔəɛɜɪʊʌɐøœ")
_LATIN_LETTERS = r"A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff"
_LATIN_WORD = (rf"[{_LATIN_LETTERS}][{_LATIN_LETTERS}0-9]*"
               rf"(?:[-'&][{_LATIN_LETTERS}0-9]+)*")
_LATIN = re.compile(r"(" + _LATIN_WORD + r"(?:[ \t]+(?:&[ \t]+)?" + _LATIN_WORD + r")*)")
_EN_FUNCTION_WORDS = frozenset(
    "a an the this that these those i you he she it we they me us them "
    "my your his her its our their is are was were be been am has have had "
    "do does did can could may might must should will would of in on at to "
    "from for with by after before and or but if because when where which "
    "who what how please".split()
)
_SYMBOL_MAP = {"ru": {"ɭ": "l", "ɵ": "o", "ʑ": "zʲ"}, "de": {"ʏ": "y"}}
_CLOSERS = r'''[)\]}'"’”」』】》]*'''
_STOPS = re.compile(r'(?:[!?…。！？;；:：,，、—]+|\.(?![\w.]))' + _CLOSERS + r'\s*')
_SENTENCE_STOPS = re.compile(r'(?:[!?…。！？]+|\.(?![\w.]))' + _CLOSERS + r'\s*')
_ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.",
    "e.g.", "i.e.", "no.", "fig.", "inc.", "ltd.", "dept.", "a.m.", "p.m.",
    "z.b.", "d.h.", "u.a.", "bzw.", "ca.", "nr.", "ggf.", "vgl.", "usw.",
    "m.", "mme.", "mlle.", "pr.", "p.ex.", "env.",
    "sra.", "srta.", "dra.", "ud.", "uds.", "p.ej.", "núm.", "aprox.",
    "г.", "гг.", "ул.", "д.", "кв.", "стр.", "рис.", "см.", "т.", "т.д.",
    "т.п.", "т.е.", "им.", "руб.",
}


def first_sentence_parts(text, protected=(), *, clause=False, clause_words=4):
    """Return a natural opening boundary and its intact tail, without repacking."""
    opens = {"(": ")", "[": "]", "{": "}", "（": "）", "【": "】",
             "《": "》", "「": "」", "『": "』", "“": "”"}
    stack = []
    for index, char in enumerate(text):
        if stack and char == stack[-1]:
            stack.pop()
            continue
        if char in opens:
            stack.append(opens[char])
            continue
        clause_stop = clause and char in ",，、;；:："
        if stack or (char not in "。！？!?." and not clause_stop) or any(a <= index < b for a, b in protected):
            continue
        if clause_stop:
            head = text[:index]
            native_letters = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff\u0e00-\u0e7f]", head)
            words = re.findall(r"[^\W\d_][\w'’'-]*", head)
            # Keep a greeting such as "Hello," attached to its following clause.
            if len(native_letters) < 4 and len(words) < clause_words:
                continue
            # The comma before an English calendar year belongs to the date.
            if char == "," and re.match(r"\s*(?:\d{4}\b|two thousand\b|nineteen\b|twenty\b)", text[index+1:]):
                continue
        left, right = text[index - 1:index], text[index + 1:index + 2]
        if char == ".":
            if left == "." or right == "." or (left.isalnum() and right.isalnum()):
                continue
            match = re.search(r"[^\W\d_][\w.]*\.$", text[:index + 1])
            word = match[0] if match else ""
            if (word.lower() in _ABBREVIATIONS
                    or re.fullmatch(r"(?:[^\W\d_]\.){2,}", word)
                    or len(word) == 2 and word[0].isupper()):
                continue
        elif char == "!" and right == "=":
            continue
        end = index + 1
        while end < len(text) and text[end] in "。！？!?\"'”’》」』)]}）】":
            end += 1
        if end > index + 1 and end < len(text) and text[end].isalnum():
            continue
        if char == "." and end < len(text) and not text[end].isspace():
            continue
        if text[:end].strip() and text[end:].strip():
            return [text[:end], text[end:]]
        break
    return [text]


def phoneme_chunks(phones, limit=220, preferred=180, first_limit=0):
    """Split only at whole-word/punctuation boundaries, retaining every phone.

    ``first_limit`` is a soft latency target: a nearby whole word takes
    precedence over emitting a tiny opening fragment. No phone is truncated
    to make a TensorRT profile fit.
    """
    if not 1 <= preferred <= limit <= 510 or not 0 <= first_limit <= limit:
        raise ValueError("Invalid Kokoro TRT phoneme chunk limits")
    remaining, chunks = phones.strip(), []
    if not remaining:
        return chunks
    while remaining:
        first = not chunks and first_limit > 0
        if len(remaining) <= (first_limit if first else limit):
            chunks.append(remaining)
            break
        stops = [m.end() for m in _STOPS.finditer(remaining) if m.end() <= limit]
        words = [m.end() for m in re.finditer(r"\s+", remaining[:limit])]
        # A leading quote or parenthesis is not a speakable first fragment.
        boundaries = sorted({end for end in stops + words
                             if any(c.isalpha() for c in remaining[:end])})
        if first:
            early = [end for end in boundaries if end <= first_limit]
            phrase = [end for end in stops if first_limit // 2 <= end <= first_limit]
            substantial = [end for end in boundaries if end >= first_limit // 2]
            choices = phrase or [end for end in early if end >= first_limit // 2] or substantial or boundaries
            end = min(choices, key=lambda value: abs(value - first_limit)) if choices else None
        else:
            natural = [end for end in stops if preferred // 2 <= end <= limit]
            choices = natural or boundaries
            end = min(choices, key=lambda value: abs(value - preferred)) if choices else None
        if end is None:
            raise ValueError(f"No whole-word Kokoro TRT boundary within {limit} phonemes")
        chunks.append(remaining[:end].strip())
        remaining = remaining[end:].lstrip()
    if "".join("".join(chunk.split()) for chunk in chunks) != "".join(phones.split()):
        raise RuntimeError("Kokoro TRT chunking changed phoneme content")
    return chunks


def sentence_parts(phones):
    ends = [0, *[m.end() for m in _SENTENCE_STOPS.finditer(phones)], len(phones)]
    return [phones[start:end].strip() for start, end in zip(ends, ends[1:])
            if phones[start:end].strip()]


def sentence_phoneme_chunks(phones, *, pack_tail=False):
    """Pack sentences within the limit, optionally carrying a long sentence's tail."""
    chunks, pending = [], ""
    for sentence in sentence_parts(phones):
        if len(sentence) > 220:
            if pending:
                chunks.append(pending)
                pending = ""
            parts = phoneme_chunks(sentence)
            chunks.extend(parts[:-1] if pack_tail else parts)
            if pack_tail:
                pending = parts[-1]
        elif pending and len(pending) + len(sentence) + 1 <= 220:
            pending += " " + sentence
        else:
            if pending:
                chunks.append(pending)
            pending = sentence
    if pending:
        chunks.append(pending)
    return chunks


class ReadingSession:
    """One node's language state; update only after complete PCM delivery."""

    def __init__(self):
        self.previous_language = None
        self.pending_language = None

    def resolve(self, frontend, text, preference):
        preference = str(preference or "auto").lower().replace("_", "-").split("-")[0]
        if preference not in ("auto", *LANGUAGES):
            raise ValueError(f"Unsupported reading language: {preference}")
        evidence = (frontend.language_evidence(text) if preference == "auto"
                    else preference)
        self.pending_language = evidence
        return evidence or self.previous_language or "zh"

    def commit(self):
        if self.pending_language is not None:
            self.previous_language = self.pending_language
        self.pending_language = None


def _hint_tokens(tokenize, subtokenize, text, words, features):
    """Bind English hints by source characters, preserving unhinted suffixes.

    Misaki's flattened token alignment can shift later hints when, for example,
    the hinted `Kokoro` is part of the single spaCy token `Kokoro-82M`.
    """
    tokens = tokenize(text, words, {})
    if not features:
        return tokens
    spans, cursor = [], 0
    for index, word in enumerate(words):
        start = text.index(word, cursor)
        cursor = start + len(word)
        if index in features:
            spans.append((start, cursor, features[index]))
    boundaries = {edge for start, end, _ in spans for edge in (start, end)}
    result, offsets, cursor = [], [], 0
    for token in tokens:
        start = text.index(token.text, cursor)
        cursor = start + len(token.text)
        cuts = [start, *sorted(edge for edge in boundaries if start < edge < cursor), cursor]
        if len(cuts) > 2:
            position = start
            for piece in subtokenize(token.text):
                position += len(piece)
                cuts.append(position)
            cuts = sorted(set(cuts))
        for left, right in zip(cuts, cuts[1:]):
            result.append(replace(token, text=text[left:right],
                whitespace=token.whitespace if right == cursor else "",
                _=type(token._)(token._)))
            offsets.append((left, right))
    for start, end, value in spans:
        head = True
        for token, (left, right) in zip(result, offsets):
            if start <= left and right <= end:
                if isinstance(value, str) and value.startswith("/"):
                    token._.is_head = head
                    token.phonemes = value.lstrip("/") if head else ""
                    token._.rating = 5
                    head = False
                elif isinstance(value, str) and value.startswith("#"):
                    token._.num_flags = value.lstrip("#")
                else:
                    token._.stress = value
    return result


class _TermMatch:
    """Lightweight match object drop-in compatible with re.Match for _TermMatcher."""
    __slots__ = ("_start", "_end", "_text", "lastgroup")

    def __init__(self, start: int, end: int, text: str, lastgroup: str):
        self._start = start
        self._end = end
        self._text = text
        self.lastgroup = lastgroup

    def start(self) -> int:
        return self._start

    def end(self) -> int:
        return self._end

    def span(self) -> tuple[int, int]:
        return (self._start, self._end)

    def group(self, idx: int = 0) -> str:
        if idx == 0:
            return self._text
        raise IndexError(idx)

    def __getitem__(self, idx: int) -> str:
        return self.group(idx)


def _lead(alternatives):
    """A lookahead for the first characters `alternatives` can start with."""
    def chars(case_sensitive):
        found = {" \t" if first == " " else first
                 for _, _, first, sensitive in alternatives if sensitive == case_sensitive}
        return "".join(re.escape(char) for char in sorted("".join(found)))
    sensitive, insensitive = chars(True), chars(False)
    return "(?=" + "|".join(([f"[{sensitive}]"] if sensitive else [])
                            + ([f"(?i:[{insensitive}])"] if insensitive else [])) + ")"


def dictionary_pattern(alternatives):
    """Compile the pronunciation dictionary into one regex (upstream 2c999c9 API)."""
    ordered = sorted(alternatives, key=lambda alternative: alternative[:2], reverse=True)
    groups = {}
    for alternative in ordered:
        groups.setdefault(alternative[2].lower(), []).append(alternative)
    word_characters = _LATIN_LETTERS + r"0-9_\u0300-\u036f"
    branches = "|".join(_lead(members) + "(?:" + "|".join(body for _, body, _, _ in members) + ")"
                        for members in groups.values())
    return re.compile((_lead(ordered) if ordered else "") + rf"(?<![{word_characters}])(?:"
                      + branches + rf")(?![{word_characters}]|\.[{word_characters}])")


class _TermMatcher:
    """O(len(text)) Trie-based replacement for giant multi-thousand-group alternation regexes.

    Preserves exact longest-form-first priority, space-collapsing (`[ \\t]+`), case sensitivity,
    and `(?<![word_chars]) ... (?![word_chars]|\\.[word_chars])` boundaries of the original regex,
    while eliminating the ~1.5s/sentence regex alternation stall when lexicons exceed 1,000+ entries.
    """

    def __init__(self, terms: list[tuple[str, str, bool]], word_characters: str):
        wc_re = re.compile(rf"[{word_characters}]")
        self._is_word_char = wc_re.match
        # Fast O(1) ASCII word-char lookup table (avoids regex overhead on 99% of checks)
        self._ascii_wc = tuple(bool(wc_re.match(chr(c))) for c in range(128))
        self._root: dict[str, dict] = {}
        # Sort identically to `alternatives.sort(reverse=True)` (longest form first)
        ordered = sorted(enumerate(terms), key=lambda kv: (-len(kv[1][0]), kv[0]))
        for priority, (_, (form, name, case_sensitive)) in enumerate(ordered):
            # Canonicalize internal runs of space/tab to a single space token in trie
            parts = re.split(r"[ \t]+", form)
            tokens: list[str] = []
            for p_idx, part in enumerate(parts):
                if p_idx:
                    tokens.append(" ")
                tokens.extend(part)
            node = self._root
            for ch in tokens:
                key = " " if ch == " " else ch.lower()
                nxt = node.get(key)
                if nxt is None:
                    nxt = {}
                    node[key] = nxt
                node = nxt
            leaves = node.setdefault("", [])
            leaves.append((priority, form, name, case_sensitive, parts))

    def _matches_case(self, raw: str, parts: list[str]) -> bool:
        if len(parts) == 1:
            return raw == parts[0]
        return re.split(r"[ \t]+", raw) == parts

    def finditer(self, text: str):
        n = len(text)
        is_wc_re = self._is_word_char
        ascii_wc = self._ascii_wc
        root = self._root
        i = 0
        while i < n:
            ch0 = text[i]
            # Check trie root FIRST: skips pure CJK/punctuation in one O(1) dict lookup!
            first_key = " " if (ch0 == " " or ch0 == "\t") else ch0.lower()
            if first_key not in root:
                i += 1
                continue
            if i > 0:
                prev = text[i - 1]
                prev_o = ord(prev)
                if (ascii_wc[prev_o] if prev_o < 128 else bool(is_wc_re(prev))):
                    i += 1
                    continue
            # Walk trie from position i, tracking best valid match by (priority)
            best = None  # (priority, end, name)
            pos = i
            cur = root
            while pos < n:
                ch = text[pos]
                if ch == " " or ch == "\t":
                    nxt = cur.get(" ")
                    if nxt is None:
                        break
                    while pos < n and (text[pos] == " " or text[pos] == "\t"):
                        pos += 1
                    cur = nxt
                else:
                    nxt = cur.get(ch.lower())
                    if nxt is None:
                        break
                    pos += 1
                    cur = nxt
                leaves = cur.get("")
                if leaves is not None:
                    # Check right boundary: (?![word_chars]|\.[word_chars])
                    if pos == n:
                        right_ok = True
                    else:
                        c_pos = text[pos]
                        o_pos = ord(c_pos)
                        if (ascii_wc[o_pos] if o_pos < 128 else bool(is_wc_re(c_pos))):
                            right_ok = False
                        elif c_pos == "." and pos + 1 < n:
                            c_nxt = text[pos + 1]
                            o_nxt = ord(c_nxt)
                            right_ok = not (ascii_wc[o_nxt] if o_nxt < 128 else bool(is_wc_re(c_nxt)))
                        else:
                            right_ok = True
                    if right_ok:
                        raw = text[i:pos]
                        for priority, _form, name, cs, parts in leaves:
                            if cs and not self._matches_case(raw, parts):
                                continue
                            if best is None or priority < best[0]:
                                best = (priority, pos, name)
                            break
            if best is not None:
                _, end, name = best
                yield _TermMatch(i, end, text[i:end], name)
                i = end
            else:
                i += 1

    def sub(self, repl, text: str) -> str:
        out = []
        last = 0
        for m in self.finditer(text):
            out.append(text[last:m.start()])
            out.append(repl(m) if callable(repl) else repl)
            last = m.end()
        out.append(text[last:])
        return "".join(out)


class Frontend:
    """Load dictionaries once; expose stateless per-utterance language evidence."""

    def __init__(self, model_dir, languages=LANGUAGES, lexicon=None):
        """Load the frontends for `languages` only: a zh/en model needs neither
        Cutlet, the espeak voices nor the Thai tokenizer and their dictionaries."""
        model_dir = Path(model_dir)
        unknown = set(languages) - set(LANGUAGES)
        if unknown:
            raise ValueError(f"unsupported frontend languages: {sorted(unknown)}")
        self._languages = tuple(lang for lang in LANGUAGES if lang in languages)
        vocab_path = model_dir / "vocab.json"
        vocab = json.loads(vocab_path.read_text()) if vocab_path.is_file() else {}
        self._native_symbols = all(vocab.get(symbol) == token for symbol, token in
                                   {"ʏ": 7, "ɭ": 8, "ɵ": 26, "ʑ": 27, "↑": 170}.items())
        # The release vendors only FastThai's pure Python code and offline data.
        # Compiled ARM dependencies come from the image's pinned requirements.
        extra = model_dir / "frontend_data"
        if extra.is_dir() and str(extra) not in sys.path:
            # Appended, not prepended: nothing in the archive may shadow an
            # installed module for the rest of the process.
            sys.path.append(str(extra))
        cache = Path(tempfile.gettempdir()) / f"kokoro-trt-frontend-{os.getuid()}"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PYTHAINLP_DATA", str(cache / "pythainlp"))
        os.environ.setdefault("PYTHAINLP_OFFLINE", "1")
        import jieba
        jieba.dt.cache_file = str(cache / "jieba.cache")
        jieba.initialize()
        from langid.langid import LanguageIdentifier, model
        from plugins.asr import _import_without_forking, _point_phonemizer_at_espeak

        # phonemizer imports dlinfo, whose import forks ldconfig; from a large
        # threaded process that fork can wedge (plugins/asr.py). Same guard.
        _point_phonemizer_at_espeak()
        with _import_without_forking():
            from phonemizer.backend import EspeakBackend
            from phonemizer.backend.espeak.wrapper import EspeakWrapper
            from misaki.cutlet import Cutlet
            from misaki.en import G2P as EnglishG2P, subtokenize
            from misaki import espeak
            from misaki.tone_sandhi import ToneSandhi
        # Importing misaki.espeak points phonemizer's class-wide EspeakWrapper at
        # the libespeak-ng bundled in espeakng-loader. Left that way, asr_kws in
        # the same process would phonemize with a different espeak than its
        # thresholds were tuned on. Point it back at the system library before
        # anything is instantiated, so the process only ever loads one espeak.
        if os.environ.get("PHONEMIZER_ESPEAK_LIBRARY"):
            EspeakWrapper.set_library(os.environ["PHONEMIZER_ESPEAK_LIBRARY"])
            EspeakWrapper.set_data_path(None)

        class EnglishWithHints(EnglishG2P):
            def tokenize(self, text, tokens, features):
                return _hint_tokens(super().tokenize, subtokenize, text, tokens, features)

        if importlib.util.find_spec("en_core_web_sm") is None:
            raise RuntimeError("Kokoro TRT requires the pinned offline en_core_web_sm model")
        self._lock = threading.RLock()
        self._identifier = LanguageIdentifier.from_modelstring(model, norm_probs=False)
        self._identifier.set_languages(self._languages)
        self._lexicon_path = Path(lexicon) if lexicon else model_dir / "frontend_lexicon.json"
        lexicon = json.loads(self._lexicon_path.read_text(encoding="utf-8"))
        cfg = lexicon["normalization"]
        self._chinese_readings = lexicon.get("chinese_readings", {})
        self._chinese_reading_lengths = sorted({len(phrase) for phrase in self._chinese_readings}, reverse=True)
        # First-character length index: skips non-matching Chinese words in O(1) instead of checking every length!
        _cr_by_first: dict[str, set[int]] = {}
        for _ph in self._chinese_readings:
            if _ph:
                _cr_by_first.setdefault(_ph[0], set()).add(len(_ph))
        self._cr_lengths_by_first = {ch: tuple(sorted(lens, reverse=True)) for ch, lens in _cr_by_first.items()}
        # V4-ported jieba phrase registration: keep critical disambiguation phrases intact (e.g. 请调高, 请重发, 单一长会话, 慢慢地, 薄老师).
        for phrase in lexicon.get("jieba_phrases", ()):
            min_freq = 5000 if len(phrase) >= 3 else 500
            jieba.add_word(phrase, freq=max(min_freq, jieba.dt.FREQ.get(phrase, 0)))
        self._unstressed_linkers = {language: frozenset(words)
                                   for language, words in lexicon.get("unstressed_linkers", {}).items()}
        self._mandatory_liaisons = lexicon.get("mandatory_liaisons", {})
        self._literal_digits = cfg["digits"]["en"]
        symbols = {"_": "underscore", ".": "dot", "-": "dash", "/": "slash",
                   "\\": "backslash", ":": "colon", "+": "plus"}
        self._literal_symbol_words = {
            symbol: {lang: cfg["operator_words"][lang][key] for lang in LANGUAGES}
            for symbol, key in symbols.items()}
        self._literal_symbol_words["@"] = {
            "zh": "at", "en": "at", "ja": "アットマーク", "ru": "собака",
            "de": "ät", "fr": "arobase", "es": "arroba", "th": "แอท"}
        for symbol, words in cfg.get("literal_symbol_words", {}).items():
            self._literal_symbol_words.setdefault(symbol, {}).update(words)
        configure_lexicon(self._lexicon_path)
        self._english = EnglishWithHints(british=False, fallback=espeak.EspeakFallback(british=False))
        self._english.lexicon.golds.update(lexicon.get("english_overrides", {}))
        for word, overrides in lexicon.get("pos_overrides", {}).items():
            self._english.lexicon.golds[word].update(overrides)
        self._read_present = self._english.lexicon.golds["read"]["DEFAULT"]
        self._lead_metal = self._english.lexicon.golds["led"]
        self._sandhi = ToneSandhi()
        self._japanese = Cutlet() if "ja" in self._languages else None
        espeak_languages = [lang for lang in ("ru", "de", "fr", "es") if lang in self._languages]
        if espeak_languages:
            available = EspeakBackend.supported_languages()
            french = next(code for code in ("fr-fr", "fr") if code in available)
        self._espeak = {lang: espeak.EspeakG2P(language=french if lang == "fr" else lang)
                        for lang in espeak_languages}
        self._thai = None
        if "th" in self._languages:
            from fastthaig2p import G2P as ThaiG2P
            from pythainlp.tokenize import Tokenizer

            self._thai = ThaiG2P()
            overrides = lexicon.get("thai_ipa_overrides", {})
            self._thai._ipa.update(overrides)
            self._thai._tokenizer._dict = self._thai._tokenizer.vocab | set(overrides)
            self._thai._tokenizer._engine = Tokenizer(
                custom_dict=self._thai._tokenizer.vocab, engine="newmm")
        entries = [entry for entry in lexicon["entries"] if entry["enabled"]]
        term_specs, self._entries, self._native_entries = [], {}, {}
        self._entry_languages = {}
        self._filename_languages = {}
        self._opening_clause_terms = set()
        self._en_word_cache = {}
        group_stress_langs = lexicon.get("initialism_group_stress", ())
        for index, entry in enumerate(entries):
            default = self._dictionary_phonemes(entry)
            # Only for the languages loaded and not already precomputed in native_phonemes:
            # avoids hundreds of espeak calls at startup when native_phonemes are precomputed!
            pre_native = entry.get("native_phonemes", {})
            native = {language: self._native(reading, language)
                      for language, reading in entry.get("native_readings", {}).items()
                      if language in self._languages and language not in pre_native}
            if group_stress_langs:
                if entry.get("phonemes") or not re.search(r"(?:^|\s)[A-Z](?:\s|$)", entry.get("spoken_english", "")):
                    grouped = default
                else:
                    grouped = self._dictionary_phonemes(entry, group_stress=True)
                native = {**dict.fromkeys(group_stress_langs, grouped), **native}
            native.update(pre_native)
            for form in [entry["term"], *entry["aliases"]]:
                name = f"w{index}_{len(term_specs)}"
                term_specs.append((form, name, bool(entry["case_sensitive"])))
                self._entries[name] = default
                self._native_entries[name] = native
                self._entry_languages[name] = tuple(entry.get("languages", ()))
                self._filename_languages[name] = tuple(entry.get("filename_languages", ()))
                if entry.get("split_opening_clause", True):
                    self._opening_clause_terms.add(name)
        word_characters = _LATIN_LETTERS + r"0-9_\u0300-\u036f\u2080-\u2089"
        self._terms = _TermMatcher(term_specs, word_characters)
        # Load lazy corpora before the first queued utterance, without running a
        # neural model or downloading resources during requests.
        for language, text in zip(LANGUAGES, (
                "你好", "Hello", "こんにちは", "Здравствуйте", "Guten Tag",
                "Bonjour", "Buenos días", "สวัสดี")):
            if language in self._languages:
                self.convert(text, language)

    def detect_language(self, text):
        return self.language_evidence(text) or "en"

    def language_evidence(self, text):
        """Return this request's language, or None for script-neutral input."""
        # Literal contents do not establish the surrounding spoken language.
        # Mask them before script checks or lexical aliases can break a filename.
        ordinary = list(text)
        for start, end in self._literal_spans(text) + [m.span() for m in _CODE.finditer(text)]:
            ordinary[start:end] = " " * (end - start)
        ordinary = "".join(ordinary)
        ordinary = re.sub(r"[\u00a0\u2000-\u200a\u202f\u205f\u3000]+", " ", ordinary)
        if re.search(r"[\u0e00-\u0e7f]", ordinary):
            return "th"
        if re.search(r"[\u3040-\u30ff]", ordinary):
            return "ja"
        if re.search(r"[\u0400-\u04ff]", ordinary):
            return "ru"
        if re.search(r"[\u4e00-\u9fff]", ordinary):
            # Pure Han text without kana is normally Chinese in this deployment;
            # callers can explicitly select Japanese for ambiguous short names.
            return "zh"
        if re.fullmatch(r"(?:Hallo|Danke|Guten\s+(?:Tag|Morgen|Abend))[.!?…]*", ordinary.strip(), re.I):
            return "de"
        greeting = ordinary.strip(" \t\r\n.!?…¡¿").lower()
        if greeting in {"bonjour", "bonsoir", "merci", "salut"}:
            return "fr"
        if greeting in {"hola", "gracias", "buenos días", "buenos dias", "buenas tardes", "buenas noches"}:
            return "es"
        ordinary = self._terms.sub(
            lambda m: m[0] if (self._entry_languages[m.lastgroup] or not any(ch.isalpha() for ch in m[0])) else " ",
            ordinary,
        )
        ordinary = re.sub(r"(?<!\w)IP(?:v[46])?(?!\w)", " ", ordinary, flags=re.I)
        spans = protected_spans(ordinary)
        spans += [m.span() for m in _unit_pattern().finditer(ordinary)]
        spans += [m.span() for m in _EN_HARDWARE.finditer(ordinary)]
        for match in _FORMULA_LIKE.finditer(ordinary):
            expression = match[0].rstrip(". \t")
            try:
                _MathParser(_TOKEN.findall(expression)).parse()
            except ValueError:
                # Code wrapper around a formula such as print(y = 2x - 3): mask the
                # inner formula so variables like 'y' are not mistaken for Spanish.
                wrap_m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]{1,20}[ \t]*\()([^()]+)(\))", expression)
                if wrap_m:
                    inner_expr = wrap_m.group(2)
                    try:
                        _MathParser(_TOKEN.findall(inner_expr)).parse()
                    except ValueError:
                        continue
                    in_start = match.start() + len(wrap_m.group(1)) - 1
                    in_end = match.start() + len(expression)
                    spans.append((in_start, in_end))
                continue
            spans.append(match.span())
        masked = list(ordinary)
        for start, end in spans:
            masked[start:end] = " " * (end - start)
        ordinary = "".join(masked)
        words = re.findall(r"[^\W\d_]+", ordinary)
        if not any(len(word) > 1 for word in words):
            return None
        if len(words) <= 3 and words[0].lower() in {
                "compruebe", "comprueba", "verifique", "verifica", "resuelva", "resuelve"}:
            return "es"
        # Short pure-ASCII English code/math/command phrases (e.g. "print y = 2x - 3",
        # "solve x + 1 = 0", "plot f(x)") are frequently misrouted to es/fr/de by
        # character-n-gram langid once the math expression is masked out.
        if len(words) <= 6 and all(w.isascii() for w in words):
            lower_words = [w.lower() for w in words]
            _non_en_stops = {
                "der", "die", "das", "und", "ist", "mit", "von", "ein", "eine", "nicht",
                "ich", "sie", "wir", "bitte", "guten", "danke", "hallo",
                "le", "la", "les", "des", "une", "est", "avec", "pour", "dans", "sur",
                "pas", "vous", "nous", "bonjour", "bonsoir", "merci", "salut",
                "el", "los", "las", "una", "por", "para", "con", "que", "del", "como",
                "pero", "hola", "gracias", "buenos", "buenas", "donde", "cuando",
            }
            _en_short_cues = {
                "print", "printf", "println", "solve", "plot", "compute", "calculate",
                "evaluate", "eval", "exec", "define", "check", "verify", "run", "open",
                "close", "save", "load", "read", "write", "send", "fetch", "push", "pull",
                "build", "compile", "deploy", "debug", "watch", "show", "display", "render",
                "update", "delete", "remove", "insert", "append", "create", "reset", "clear",
                "flush", "parse", "encode", "decode", "convert", "search", "find", "match",
                "split", "join", "merge", "patch", "diff", "echo", "return", "import",
                "yield", "raise", "assert", "throw", "catch", "await", "async", "while",
                "break", "continue", "switch", "struct", "const", "let", "def", "func",
                "input", "output", "value", "result", "equals", "given", "where", "when",
                "then", "please", "hello", "hi", "hey", "thanks", "thank", "okay", "yes",
                "true", "false", "none", "warning", "failed", "passed", "ready", "done",
                "next", "back", "help", "exit", "quit", "upgrade", "install", "enable",
                "disable", "connect", "disconnect", "timeout", "retry", "setting",
                "settings", "prompt", "layer", "batch", "speed", "pitch", "voice", "file",
                "path", "line", "script", "query", "queue", "stack", "graph", "tree",
                "node", "edge", "frame", "chunk", "stream", "buffer", "socket", "packet",
                "thread", "memory", "kernel", "driver", "device", "battery", "network",
                "server", "reboot", "shutdown", "welcome", "good", "morning", "evening",
                "night", "sorry", "start", "stop", "test", "ok", "status", "error",
            }
            cue_hits = sum(1 for w in lower_words if w in _en_short_cues)
            en_golds = self._english.lexicon.golds
            all_en_vocab = all(
                len(w) <= 1 or w in _en_short_cues or w in _EN_FUNCTION_WORDS or w in en_golds
                for w in lower_words
            )
            if (not any(w in _non_en_stops for w in lower_words)
                    and all_en_vocab
                    and ((len(words) <= 3 and cue_hits >= 1) or cue_hits >= 2)):
                return "en"
        with self._lock:
            return self._identifier.classify(ordinary)[0]

    def bilingual_sentence_groups(self, text, inherited_language):
        """Group complete Mandarin and English sentences by reading language."""
        if not re.search(r"[\u4e00-\u9fff]", text) or not re.search(r"[A-Za-z]", text):
            return []
        protected = self._literal_spans(text) + [m.span() for m in self._terms.finditer(text)]
        protected += [m.span() for m in _PHONE_HINT.finditer(text)]
        first = first_sentence_parts(text, protected)
        if len(first) == 1:
            return []

        # Treat filenames, product labels, model numbers and quantities as
        # neutral. English prose needs evidence beyond its technical terms.
        ordinary = list(text)
        neutral = (protected + [m.span() for m in _CODE.finditer(text)]
                   + [m.span() for m in _unit_pattern().finditer(text)]
                   + [m.span() for m in _EN_HARDWARE.finditer(text)])
        for left, right in neutral:
            ordinary[left:right] = " " * (right - left)
        ordinary = "".join(ordinary)

        groups, seen = [], set()
        start, language = 0, inherited_language
        while first:
            head = first[0]
            end = start + len(head)
            evidence = self.language_evidence(head)
            if evidence not in (None, "zh", "en"):
                return []
            if evidence == "en":
                words = re.findall(_LATIN_WORD, ordinary[start:end])
                if len(words) < 2 or not (any(word.lower() in _EN_FUNCTION_WORDS for word in words)
                                          or sum(word.islower() for word in words) >= 3):
                    evidence = None
            if evidence:
                seen.add(evidence)
                language = evidence
            if groups and groups[-1][1] == language:
                group, _ = groups[-1]
                groups[-1] = (group + head, language)
            else:
                groups.append((head, language))
            if len(first) == 1:
                break
            start = end
            first = first_sentence_parts(text[start:],
                                         [(a - start, b - start) for a, b in protected if b > start])
        return groups if seen == {"zh", "en"} else []

    def _dictionary_matches(self, text, language):
        return (match for match in self._terms.finditer(text)
                if not self._entry_languages[match.lastgroup]
                or language in self._entry_languages[match.lastgroup])

    def _dictionary_phonemes(self, entry, *, group_stress=False):
        if entry.get("phonemes"):
            return entry["phonemes"]
        parts = []
        for letters, words in groupby(entry["spoken_english"].split(),
                key=lambda word: bool(re.fullmatch(r"[A-Z]", word))):
            if letters:
                # Explicitly spaced letters remain separate spoken words.
                values = [self._english.lexicon.get_NNP(word)[0] for word in words]
                if group_stress:
                    # Match Misaki's initialism stress without joining its words.
                    values[:-1] = [value.replace("ˈ", "ˌ") for value in values[:-1]]
                parts.extend(values)
            else:
                phrase = " ".join(words).lower()
                cached = self._en_word_cache.get(phrase)
                if cached is None:
                    toks = phrase.split()
                    golds = self._english.lexicon.golds
                    direct = []
                    for tok in toks:
                        gval = golds.get(tok)
                        if isinstance(gval, str):
                            direct.append(gval)
                        elif isinstance(gval, dict) and isinstance(gval.get("DEFAULT"), str):
                            direct.append(gval["DEFAULT"])
                        else:
                            direct = None
                            break
                    cached = " ".join(direct) if direct else self._english(phrase)[0]
                    self._en_word_cache[phrase] = cached
                parts.append(cached)
        return " ".join(parts)

    def _english_context_readings(self, text, protected, source_text):
        protected = [*protected, *(m.span() for m in _PHONE_HINT.finditer(text))]
        calendar = re.search(r"\b(?:in|during)\s+(?:the year\s+)?\d{4}\b", source_text, re.I)
        readings = []
        for match in re.finditer(r"\b(read|lead)\b", text, re.I):
            if any(match.start() < end and match.end() > start for start, end in protected):
                continue
            before, after = text[:match.start()], text[match.end():]
            left = re.split(r"[.!?;\n]", before)[-1]
            right = re.split(r"[.!?;\n]", after, 1)[0]
            clause = left + match[0] + right
            if match[0].lower() == "read":
                habitual = re.search(r"\b(?:every|each) (?:day|morning|week)\b|\b(?:daily|usually|regularly)\b", clause, re.I)
                subject = re.fullmatch(r"\s*(?:(?:every|each) (?:day|morning|week)[,\s]+)?"
                                       r"(?:I|we|you|they)\s+(?:(?:usually|often|regularly)\s+)?", left, re.I)
                past = re.search(r"\b(?:yesterday|ago|last|had|did|was|were)\b|\bused\s+to\b|"
                                 r"\b(?:in|during)\s+(?:the year\s+)?\d{4}\b|"
                                 r"\b(?:before|after|when|until|while)\s+(?:I|we|you|they|he|she|it)\b", clause, re.I)
                if habitual and subject and not past and not calendar:
                    readings.append((*match.span(), self._read_present))
            elif (re.match(r"\s+(?:pipes?|paint|poisoning|metal)\b", right, re.I) or
                  re.search(r"\bpipes?\s+(?:contain|contains|contained)\s+$", left, re.I) or
                  (re.search(r"\b(?:metal|element)\s+$", left, re.I) and
                   re.match(r"\s+(?:is|has|was)\b|\s*$", right, re.I))):
                # Metal lead and the native dictionary's "led" have the same reading.
                readings.append((*match.span(), self._lead_metal))
        for match in re.finditer(r"\b([aApP])\.[mM]\.(?=\s*$|\s+(?:Which|Please|Then|We|It|This|That|I)\b)", text):
            if not any(match.start() < end and match.end() > start for start, end in protected):
                # Preserve an explicit sentence stop in the native phone hint;
                # spaCy otherwise folds the final dot into the abbreviation.
                readings.append((match.start(), match.end(),
                                 self._english.lexicon.get_NNP(match[1].upper() + "M")[0] + "."))
        return readings

    def _chinese(self, text):
        import cn2an
        import jieba.posseg as psg
        from misaki.zh import ZHG2P
        from pypinyin import lazy_pinyin, Style
        readings = self._chinese_readings
        # A transliterated name's middle dot is a word boundary, not a phone.
        text = re.sub(r"(?<=[\u4e00-\u9fff])·(?=[\u4e00-\u9fff])", " ", text)
        text = ZHG2P.map_punctuation(
            cn2an.transform(text.replace("–", "，").replace("‘", '"').replace("’", '"'), "an2cn")
        )
        parts = []
        for span in re.findall(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff]+", text):
            if not re.fullmatch(r"[\u4e00-\u9fff]+", span):
                parts.append(span)
                continue
            words = [(word, pos) for word, pos in psg.lcut(span)]
            modal_de = {
                index for index, (word, pos) in enumerate(words)
                if (not index or words[index - 1][0] in {
                    "还", "必须", "我", "你", "他", "她", "我们", "你们", "他们", "咱们", "大家",
                    "这", "这个", "那个", "都", "就", "也", "还是", "总", "可", "现在", "这里"})
                and ((word == "得" and pos in {"ud", "v", "d"} and index + 1 < len(words)
                      and words[index + 1][0] in {
                          "先", "尽快", "重新", "重新启动", "重试", "重算", "重测", "重发",
                          "仔细", "仔细地", "认真", "认真地", "好好", "赶紧", "马上", "立刻"})
                     or (word == "得去" and pos == "v"))
            }
            # Retain pypinyin's phrase context, including phrases Jieba splits differently.
            contextual = lazy_pinyin(span, style=Style.TONE3, neutral_tone_with_five=True,
                                     errors=lambda unknown: list(unknown))
            # A title and a surname may be separate Jieba tokens. Match full
            # phrases across token boundaries without changing larger words.
            boundaries = list(accumulate((len(word) for word, _ in words), initial=0))
            ends = set(boundaries)
            covered = 0
            locked_positions = set()
            for start in boundaries[:-1]:
                if start < covered:
                    continue
                cand_lens = self._cr_lengths_by_first.get(span[start])
                if not cand_lens:
                    continue
                for length in cand_lens:
                    end = start + length
                    if end in ends and (reading := readings.get(span[start:end])):
                        contextual[start:end] = reading
                        locked_positions.update(range(start, end))
                        covered = end
                        break
            syllables = []
            offset = 0
            _tiao_follow = set("高低大小多少快慢亮暗暖冷强弱轻重到至成为回节整优参好准稳平正齐远近宽窄长短松紧频音光温速压焦档")
            _wei2_prev_suffix = (
                "公式", "版本", "版本号", "值", "结果", "阈值", "均值", "差值", "比值", "概率",
                "系数", "半径", "直径", "面积", "体积", "周长", "长度", "宽度", "高度", "速度",
                "密度", "温度", "湿度", "频率", "功率", "电压", "电流", "电阻", "时延", "延迟",
                "耗时", "比例", "占比", "范围", "区间", "坐标", "矩阵", "维度", "形状", "尺寸",
                "大小", "型号", "名称", "类型", "格式", "状态", "模式", "级别", "等级", "上限",
                "下限", "目标", "标准", "单位", "价格", "售价", "单价", "总价", "成本", "营收",
                "利润", "份额", "排名", "编号", "代号", "序号", "密码", "地址", "端口", "路径",
                "复杂度", "公差", "车牌号", "环境", "小数", "整数", "分数", "常数", "参数",
                "变量", "特征", "权重", "误差", "精度", "容量", "带宽", "速率", "距离", "角度",
                "率", "量", "数", "度", "比", "差", "积", "和", "商", "余", "分母", "分子", "指标",
            )
            _buwei_follow = {"零", "空", "负", "正", "真", "假", "一", "二", "所动", "过"}
            for index, (word, pos) in enumerate(words):
                word_start = offset
                phones = contextual[offset:offset + len(word)]
                offset += len(word)
                previous, previous_pos = words[index - 1] if index else ("", "")
                following, following_pos = words[index + 1] if index + 1 < len(words) else ("", "")
                # V4-ported _is_particle_de: handle AA+地 (轻轻地/慢慢地) AND protect 一块地/这片地 -> dì!
                # Never clobber positions explicitly locked by curated chinese_readings (e.g. 上地, 着地, 长嘴地鸫)!
                if len(word) == 3 and word[0] == word[1] and word.endswith("地") and (word_start + 2) not in locked_positions:
                    if pos == "z":
                        phones[-1] = "de5"
                    else:
                        sub_mod = psg.lcut(word[:-1])
                        if len(sub_mod) == 1 and sub_mod[0].word == word[:-1] and sub_mod[0].flag in ("a", "ad", "d", "z"):
                            phones[-1] = "de5"
                elif word == "地" and pos == "uv" and word_start not in locked_positions:
                    if index > 0 and not previous_pos.startswith(("m", "q", "r")):
                        phones[0] = "de5"
                elif word == "地调" and word_start not in locked_positions and following and following[0] in _tiao_follow and not previous.endswith(("地质", "矿产", "局", "院", "所")):
                    phones[0] = "de5"
                    phones[1] = "tiao2"
                elif len(word) == 2 and word[0] == "地" and word_start not in locked_positions and previous and (
                    previous_pos in {"a", "ad", "d", "z"}
                    or previous in {"仔细", "认真", "好好", "快速", "迅速", "慢慢", "轻轻", "安静", "耐心", "飞快", "准确", "严格", "彻底", "轻松", "冷静"}
                ) and word not in {
                    "地图", "地点", "地址", "地区", "地方", "地面", "地形", "地势", "地质", "地球", "地理",
                    "地标", "地段", "地块", "地位", "地盘", "地域", "地带", "地下", "地上", "地板", "地铁", "地震", "地道", "地名",
                }:
                    phones[0] = "de5"
                elif word == "倒数" and following and following.startswith("第"):
                    phones[0] = "dao4"
                    phones[1] = "shu3"
                elif word == "为" and (
                    (previous and (
                        previous.endswith(_wei2_prev_suffix)
                        or previous in {"设", "记", "称", "作", "成", "视", "转", "定", "调", "改", "换", "降", "升", "折", "算"}
                        or (previous == "不" and (
                            (index >= 2 and words[index - 2][0].endswith(_wei2_prev_suffix))
                            or following in _buwei_follow
                        ))
                    ))
                ):
                    phones[0] = "wei2"
                elif word == "不为" and (
                    (previous and previous.endswith(_wei2_prev_suffix))
                    or following in _buwei_follow
                ):
                    phones[0] = "bu4"
                    phones[1] = "wei2"
                elif word.endswith("为") and len(word) >= 2 and word[:-1] in {"设", "设置", "设定", "指定", "定义", "调整", "改", "调", "定", "记", "称", "作", "成", "视", "转", "换算", "简化", "映射", "解析", "编译", "导出", "升级", "切换", "配置", "默认"}:
                    phones[-1] = "wei2"
                elif index in modal_de:
                    phones[0] = "dei3"
                elif word == "得" and pos == "ud":
                    complement = following_pos in {"a", "ad"}
                    if following in {"很", "太", "再", "非常", "更", "不", "比较"} and index + 2 < len(words):
                        complement = words[index + 2][1] in {"a", "ad"}
                    if previous_pos.startswith("v") and complement:
                        phones[0] = "de5"
                elif word == "长" and previous in {"耗时", "更", "较", "比较"}:
                    phones[0] = "chang2"
                if index + 1 in modal_de and phones[-1].endswith("3"):
                    phones[-1] = phones[-1][:-1] + "2"
                syllables.extend(phones)
            # Choose contextual readings before native merging of 不/一/three-tone groups.
            rendered = []
            offset = 0
            for word, pos in self._sandhi.pre_merge_for_modify(words):
                phones = syllables[offset:offset + len(word)]
                offset += len(word)
                phones = self._sandhi._bu_sandhi(word, phones)
                phones = self._sandhi._yi_sandhi(word, phones)
                phones = _numeral_yi(word, phones)
                phones = self._sandhi._three_sandhi(word, phones)
                rendered.append("".join(ZHG2P.py2ipa(phone) for phone in phones))
            parts.append(" ".join(rendered))
        return "".join(parts).replace(chr(815), "")

    def _thai_phones(self, text):
        from fastthaig2p import normalize, ipa_to_kokoro
        from fastthaig2p.fallback import fallback_g2p
        parts = []
        for token in self._thai._tokenizer.tokenize(normalize(text)):
            if not token.strip():
                continue
            parts.append(token if all(category(c).startswith("P") for c in token)
                         else self._thai._ipa.get(token) or fallback_g2p(token))
        ipa = " ".join(parts)
        phones = re.sub(r"/[^/]+/", lambda match: ipa_to_kokoro(match[0]).replace(".", ""), ipa)
        return phones if self._native_symbols else phones.translate(str.maketrans({"→": "", "↑": "→"}))

    def _native(self, text, language):
        if language == "en":
            return self._english(text)[0]
        if language == "zh":
            return self._chinese(text)
        if language == "ja":
            return self._japanese(text.replace("/", " スラッシュ "))[0].translate(
                str.maketrans({"«": "(", "»": ")"}))
        if language == "es":
            text = text.replace("¿", "").replace("¡", "")
        if language == "th":
            return self._thai_phones(text)
        phones = self._espeak[language](text)[0]
        return phones if self._native_symbols else phones.translate(str.maketrans(_SYMBOL_MAP.get(language, {})))

    def _literal_spans(self, text):
        spans = protected_spans(text)
        # The notation parser's Unicode word boundary misses "report-v2.txtを".
        # Reuse that parser on ASCII runs, preserving offsets and still requiring
        # a recognized literal; a bare a_b remains ordinary frontend input.
        for match in re.finditer(r"[!-~]*[_.][!-~]*", text):
            spans.extend((match.start() + start, match.start() + end)
                         for start, end in protected_spans(match[0]))
        return spans

    def _expand_literal_symbols(self, text, language, spans=None):
        words = self._literal_symbol_words
        if not any(symbol in text for symbol in words):
            return text
        spans = self._literal_spans(text) if spans is None else spans
        replacements = {}
        if language == "en":
            for match in re.finditer(r"(?<!\d)0\d+(?!\d)", text):
                if any(start <= match.start() and match.end() <= end for start, end in spans):
                    replacements.update({i: " " + self._literal_digits[int(text[i])] + " "
                                         for i in range(match.start(), match.end())})
        elif language == "ru":
            cfg = _config()
            for start, end in spans:
                for match in re.finditer(r"(?<![A-Za-z0-9])[vV](\d+(?:\.\d+)*)(?![A-Za-z0-9]|\.\d)", text[start:end]):
                    # In a filename, v2 must not become English "vee two"
                    # between native-language underscore and dot readings.
                    pieces = [cfg["letters"][language]["v"]]
                    for index, component in enumerate(match[1].split(".")):
                        if index:
                            pieces.append(words["."][language])
                        pieces.append(_digits(component, language, cfg)
                                      if len(component) >= 4 or len(component) > 1 and component.startswith("0")
                                      else _number(component, language, cfg))
                    replacements.update({i: "" for i in range(start + match.start(), start + match.end())})
                    replacements[start + match.start()] = " " + _join(pieces, language) + " "
        return "".join(
            replacements[index] if index in replacements else
            " " + words[char][language] + " "
            if char in words and any(start <= index < end for start, end in spans)
            else char for index, char in enumerate(text))

    def _prepare_text(self, text, language):
        if language == "auto":
            language = self.detect_language(text)
        if language not in self._languages:
            raise ValueError(f"Unsupported Kokoro TRT language: {language}")
        # Normalize Unicode non-breaking/figure hyphens, inline code backticks, and Markdown table pipes outside protected spans.
        def _clean_outside_protected(raw: str, lang: str) -> str:
            # Unwrap Markdown inline code backticks (`...`) BEFORE protected_spans so URLs/paths inside stay protected while backticks never leak as OOV!
            raw = re.sub(r"`([^`\n]+)`", r"\1", raw)
            prot = protected_spans(raw)
            pause = "，" if lang in ("zh", "ja") else ", "

            def _clean_seg(seg: str, *, at_start: bool = False, at_end: bool = False) -> str:
                seg = seg.translate(_FULLWIDTH_SAFE)
                # Normalize Unicode typographic spaces (EN/EM/ideographic/NBSP, e.g. 新华社 "记者郝薇薇 高山")
                # to ASCII space so they never drop as OOV symbols.
                seg = re.sub(r"[\u00a0\u2000-\u200a\u202f\u205f\u3000]+", " ", seg)
                seg = re.sub(r"(?<=\d)：(?=\d)", ":", seg)
                seg = re.sub(r"(?<=\d)．(?=\d)", ".", seg)
                # Strip emojis / pictographs / variation selectors / decorative marks (prevent OOV drops in LLM replies)
                seg = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\uFE0F\u200D©®™※★☆]", "", seg)
                # Strip Markdown inline code backticks (`code`) so code tokens normalize cleanly with zero OOV '`'
                seg = re.sub(r"`([^`\n]+)`", r"\1", seg)
                # Unwrap inline LaTeX ($...$, never matching currency like $199-$299) and map LaTeX macros to Unicode math!
                _LATEX_GREEK = {
                    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
                    "zeta": "ζ", "eta": "η", "theta": "θ", "iota": "ι", "kappa": "κ", "lambda": "λ",
                    "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
                    "tau": "τ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
                    "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
                    "times": "×", "cdot": "·", "div": "÷", "pm": "±", "leq": "≤", "le": "≤",
                    "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠", "approx": "≈", "infty": "∞",
                    "sum": "∑", "prod": "∏", "int": "∫", "partial": "∂", "nabla": "∇",
                    "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆", "cap": "∩", "cup": "∪",
                    "forall": "∀", "exists": "∃", "to": "→", "rightarrow": "→", "Rightarrow": "⇒", "Leftrightarrow": "⇔",
                    "perp": "⊥", "parallel": "∥", "angle": "∠", "triangle": "△", "equiv": "≡", "propto": "∝",
                }
                def _unwrap_latex(m):
                    inner = m.group(1).strip()
                    if not inner or inner[0].isdigit():
                        return m.group(0)
                    # Only unwrap if inner contains LaTeX backslash or math operator/caret
                    if "\\" not in inner and not re.search(r"[=^_<>+\-*/]", inner):
                        return m.group(0)
                    # First convert LaTeX partial fraction \frac{\partial A}{\partial B} -> ∂A/∂B
                    inner = re.sub(r"\\frac\{\\partial[ \t]*([A-Za-z])\}\{\\partial[ \t]*([A-Za-z])\}", r"∂\1/∂\2", inner)
                    # Normalize LaTeX exponents ^{...} -> ^(...) (keeping \int_0^{\infty} intact via negative lookbehind on \int/\sum/\prod)
                    inner = re.sub(r"(?<!\\int_0)(?<!\\int_\{0\})\^\{([^{}]+)\}", lambda em: f"^({em.group(1)})", inner)
                    # Replace LaTeX macros (Greek + operators) BEFORE \frac so \frac{\sin(x)}{x} and e^(i\pi) normalize cleanly
                    inner = re.sub(r"\\(?!frac\b|sqrt\b|lim\b|sin\b|cos\b|tan\b|log\b|ln\b)([A-Za-z]+)", lambda gm: _LATEX_GREEK.get(gm.group(1), gm.group(1)), inner)
                    inner = re.sub(r"\\(lim|sin|cos|tan|log|ln)\b", r"\1", inner)
                    # Convert \sqrt{...} BEFORE \frac so nested \frac{-b \pm \sqrt{b^2 - 4ac}}{2a} unwraps cleanly!
                    for _ in range(3):
                        inner_new = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", inner)
                        if inner_new == inner:
                            break
                        inner = inner_new
                    def _fmt_frac(fm):
                        num, den = fm.group(1).strip(), fm.group(2).strip()
                        n_s = num if re.fullmatch(r"[A-Za-z0-9]+", num) else f"({num})"
                        d_s = den if re.fullmatch(r"[A-Za-z0-9]+", den) else f"({den})"
                        return f"{n_s}/{d_s}"
                    for _ in range(3):
                        inner_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", _fmt_frac, inner)
                        if inner_new == inner:
                            break
                        inner = inner_new
                    return inner
                seg = re.sub(r"\$([^$\n]{1,120})\$", _unwrap_latex, seg)
                # Normalize bare LaTeX-style exponents ^{...} outside $...$ (e.g. e^{iπ}, e^{-x} -> e^(iπ), e^(-x)), NEVER touching ∫/∑/∏ upper bounds!
                def _bare_exp(m, _s=seg):
                    if re.search(r"[∫∑∏][^ \t]{0,12}$", _s[:m.start()]):
                        return m.group(0)
                    return f"^({m.group(1)})"
                seg = re.sub(r"(?<=[A-Za-z0-9)π])\^\{([^{}\n]{1,24})\}", _bare_exp, seg)
                # Normalize combining macron conjugate/mean bars & circumflex hat variables in zh (z̄ -> Z拔, ŷ/x̂ -> Y帽/X帽)
                if lang == "zh":
                    seg = re.sub(r"([A-Za-z])\u0304", lambda m: f"{m.group(1).upper()}拔", seg)
                    seg = re.sub(r"([A-Za-z])\u0302", lambda m: f"{m.group(1).upper()}帽", seg)
                    seg = seg.replace("ŷ", "Y帽").replace("Ŷ", "Y帽").replace("ŵ", "W帽").replace("Ŵ", "W帽")
                    # Inner product ⟨u, v⟩, real vector space ℝ^d / ℝ^n, matrix transpose ^T, and prefix logic-not ¬A
                    seg = re.sub(r"⟨([^⟩,]{1,20}),[ \t]*([^⟩,]{1,20})⟩", r" \1 与 \2 的内积 ", seg)
                    seg = re.sub(r"ℝ\^([A-Za-z0-9]+)", lambda m: f" {m.group(1)} 维实数空间 ", seg)
                    seg = re.sub(r"(?<=[A-Za-z0-9)）])\^T(?![A-Za-z0-9_])", "的转置", seg)
                    seg = re.sub(r"¬(?=[A-Za-z(（])", "非 ", seg)
                elif lang == "en":
                    seg = re.sub(r"⟨([^⟩,]{1,20}),[ \t]*([^⟩,]{1,20})⟩", r" inner product of \1 and \2 ", seg)
                    seg = re.sub(r"ℝ\^([A-Za-z0-9]+)", lambda m: f" R to the {m.group(1)} ", seg)
                    seg = seg.replace("ŷ", "y hat").replace("Ŷ", "Y hat").replace("ŵ", "w hat").replace("Ŵ", "W hat")
                    seg = re.sub(r"(?<=[A-Za-z0-9)])(?:\^T|ᵀ)(?![A-Za-z0-9_])", " transpose", seg)
                    seg = re.sub(r"(?<=[A-Za-z0-9)])⁻¹", " inverse", seg)
                    seg = re.sub(r"¬(?=[A-Za-z(])", "not ", seg)
                if lang == "zh":
                    def _rep_circled(m, _s=seg):
                        prev = _s[:m.start()].rstrip()
                        lead = "" if (not prev or prev[-1] in "，,。；;：:！？!、([{（【") else "，"
                        return lead + _CIRCLED_ZH[m.group()]
                    seg = _CIRCLED_RE.sub(_rep_circled, seg)
                    seg = _ROMAN_RE.sub(lambda m: _ROMAN_ZH[m.group()], seg)
                    # Fix double-negative temperature ("零下 -15.5℃" -> "零下15.5℃")
                    seg = re.sub(r"零下[ \t]*[−-](?=\d)", "零下", seg)
                    # Programming/math operators before generic equality/math: ===, !==, +=, -=, idx++, retry-- (never C++!)
                    seg = re.sub(r"===", " 全等于 ", seg)
                    seg = re.sub(r"!==", " 不全等于 ", seg)
                    seg = re.sub(r"(?<=[A-Za-z0-9_)])[ \t]*!=[ \t]*(?=[A-Za-z0-9_(])", " 不等于 ", seg)
                    seg = re.sub(r"\+=", " 加等于 ", seg)
                    seg = re.sub(r"(?<=[A-Za-z0-9 \t])-=(?=[ \t]*[A-Za-z0-9])", " 减等于 ", seg)
                    seg = re.sub(r"(?<![A-Za-z0-9_])(?![Cc]\+\+)([A-Za-z][A-Za-z0-9_]{0,15})\+\+(?![A-Za-z0-9_])",
                                 lambda m: f"{m.group(1).upper() if len(m.group(1)) == 1 else m.group(1)} 加加", seg)
                    seg = re.sub(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]{0,15})--(?![A-Za-z0-9_-])",
                                 lambda m: f"{m.group(1).upper() if len(m.group(1)) == 1 else m.group(1)} 减减", seg)
                    # ASCII math subscripts (x_1, x_2 -> x₁, x₂) in math clauses so _MathParser parses x_1 + x_2 = 10 natively!
                    _ASCII_TO_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
                    def _rep_ascii_sub(m, _s=seg):
                        ctx = _s[max(0, m.start() - 20):min(len(_s), m.end() + 20)]
                        if re.search(r"[=+\-−*/^]|等于|公式|下标|方程|求和", ctx):
                            return m.group(1) + m.group(2).translate(_ASCII_TO_SUB)
                        return m.group(0)
                    seg = re.sub(r"(?<![A-Za-z0-9_])([A-Za-z])_([0-9])(?![A-Za-z0-9_])", _rep_ascii_sub, seg)
                seg = seg.translate(str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-"}))
                # Repeated decorative tildes ("哈哈~~~" -> "哈哈，")
                seg = re.sub(r"[~～]{2,}", pause, seg)
                # Equality operator == ("x == 0" -> "x 等于 0", not "等于 等于")
                seg = re.sub(r"==", " 等于 " if lang == "zh" else " equals ", seg)
                # Flow arrows ("->" / "=>" / "→" / "➡") -> natural spoken connector (no OOV)
                arrow_rep = " 到 " if lang == "zh" else ", "
                seg = re.sub(r"[ \t]*(?:->|=>|[→➡])[ \t]*", arrow_rep, seg)
                # Prose citations like "[1]" / "[2]" (not numeric intervals "[0, 1]") -> drop OOV brackets
                seg = re.sub(r"\[(\d{1,3})\]", r"\1", seg)
                seg = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", seg)
                seg = re.sub(r"(?m)^[ \t]*[-*•][ \t]+", "", seg)
                seg = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", seg)
                seg = re.sub(r"__([^_\n]+)__", r"\1", seg)
                # Math divergence/conditional pipes inside parens: KL(P || Q), p(y|x), ASCII norms ||x||₂, AND math absolute value |a|, |x - y| BEFORE Markdown table pipes!
                div_rep = r"(\1 与 \2)" if lang == "zh" else r"(\1, \2)"
                cond_rep = r"(\1 给定 \2)" if lang == "zh" else r"(\1 given \2)"
                seg = re.sub(r"\(([A-Za-z0-9_., \t]+)[ \t]*\|\|[ \t]*([A-Za-z0-9_., \t]+)\)", div_rep, seg)
                seg = re.sub(r"\|\|([A-Za-z0-9+\-− ]{1,12})\|\|", r"‖\1‖", seg)
                seg = re.sub(r"\(([A-Za-z0-9_., \t]+)[ \t]*\|[ \t]*([A-Za-z0-9_., \t]+)\)", cond_rep, seg)
                if lang == "zh":
                    # Programming bitwise & logical operators in zh BEFORE Markdown table pipe cleanup (never touch R&D / AT&T!)
                    seg = re.sub(r"(?<=[A-Za-z0-9_)])[ \t]*\|\|[ \t]*(?=[A-Za-z0-9_(])", " 逻辑或 ", seg)
                    seg = re.sub(r"(?<=[A-Za-z0-9_)])[ \t]*&&[ \t]*(?=[A-Za-z0-9_(])", " 逻辑与 ", seg)
                    seg = re.sub(r"(?<=[A-Za-z0-9_)])[ \t]*<<[ \t]*(?=[A-Za-z0-9_(])", " 左移 ", seg)
                    seg = re.sub(r"(?<=[A-Za-z0-9_)])[ \t]*>>[ \t]*(?=[A-Za-z0-9_(])", " 右移 ", seg)
                    seg = re.sub(r"(?<![A-Za-z0-9_])~(?=[A-Za-z])", "按位取反 ", seg)
                    if re.search(r"位运算|按位|左移|右移|逻辑与|逻辑或|按位取反", seg):
                        seg = re.sub(r"(?<=[A-Za-z0-9_)])[ \t]+&[ \t]+(?=[A-Za-z0-9_(])", " 按位与 ", seg)
                        seg = re.sub(r"(?<=[A-Za-z0-9_)])[ \t]+\|[ \t]+(?=[A-Za-z0-9_(])", " 按位或 ", seg)
                        seg = re.sub(r"(?<=[A-Za-z0-9_)])[ \t]+\^[ \t]+(?=[A-Za-z0-9_(])", " 按位异或 ", seg)
                    def _rep_abs(m, _s=seg):
                        ctx = _s[max(0, m.start() - 16):min(len(_s), m.end() + 16)]
                        if re.search(r"[=<>≤≥≠≈·×÷+\-−]|不等式|绝对值|点积|向量|公式|sin|cos", ctx):
                            inner = m.group(1)
                            if re.fullmatch(r"[A-Za-z]", inner):
                                return f" {inner.upper()}的绝对值 "
                            return f" {inner} 的绝对值 "
                        return m.group(0)
                    seg = re.sub(r"\|([A-Za-z0-9](?:[A-Za-z0-9₀-₉()+\-− ]{0,18}[A-Za-z0-9₀-₉)])?)\|", _rep_abs, seg)
                elif lang == "en":
                    def _rep_abs_en(m, _s=seg):
                        ctx = _s[max(0, m.start() - 16):min(len(_s), m.end() + 16)]
                        if re.search(r"[=<>≤≥≠≈·×÷+\-−]|\b(?:abs|absolute|norm|complex|modulus|inequality)\b", ctx, re.I):
                            inner = m.group(1)
                            if re.fullmatch(r"[A-Za-z]", inner):
                                return f" absolute value of {inner.upper()} "
                            return f" absolute value of {inner} "
                        return m.group(0)
                    seg = re.sub(r"\|([A-Za-z0-9](?:[A-Za-z0-9₀-₉()+\-− ]{0,18}[A-Za-z0-9₀-₉)])?)\|", _rep_abs_en, seg)
                if at_start:
                    seg = re.sub(r"^[ \t]*\|[ \t]*", "", seg)
                if at_end:
                    seg = re.sub(r"[ \t]*\|[ \t]*$", "", seg)
                seg = re.sub(r"(?m)\n[ \t]*\|[ \t]*", "\n", seg)
                seg = re.sub(r"(?m)[ \t]*\|[ \t]*(?=\n)", "", seg)
                seg = re.sub(r"[ \t]*\|[ \t]*", pause, seg)
                return seg

            out, last = [], 0
            sorted_prot = sorted(prot)
            for idx_p, (a, b) in enumerate(sorted_prot):
                if b <= last:
                    continue
                a = max(a, last)
                out.extend((_clean_seg(raw[last:a], at_start=(last == 0), at_end=False), raw[a:b]))
                last = b
            out.append(_clean_seg(raw[last:], at_start=(last == 0), at_end=True))
            return "".join(out)

        text = _clean_outside_protected(text, language)
        flattened = re.sub(r"[\r\n]", " ", text)
        protected_lines = (protected_spans(flattened)
                           + [m.span() for m in self._dictionary_matches(flattened, language)]
                           + [m.span() for m in _unit_pattern(language).finditer(flattened)]
                           + [m.span() for m in _FORMULA_LIKE.finditer(flattened)])
        text = re.sub(r"[\r\n]", lambda m: " " if any(a <= m.start() < b for a, b in protected_lines)
                      else m[0], text)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) > 1:
            parts = [lines[0]]
            for left, right in zip(lines, lines[1:]):
                stopped = any(m.end() == len(left) for m in _STOPS.finditer(left))
                continuation = re.search(r"[=+−*/^×÷-]$", left) or re.match(r"[=+−*/^×÷-]", right)
                starts_punct = bool(re.match(r"^[，,。！？；：、）\)\]》」』”’]", right))
                sep = "" if starts_punct else (" " if stopped or continuation else ", ")
                parts.extend((sep, right))
            text = "".join(parts)
        with self._lock:
            # Keep multi-character numbered/symbolic curated names intact (never single-char operators like '+' or bare units like 'm/s',
            # EXCEPT bare middle-dot unit names like 'N·m' / 'mN·m' when NOT preceded by a number so math '·' doesn't rewrite them to 'times'!).
            _unit_keys = set(_config().get("units", {}))
            names = [m.span() for m in self._dictionary_matches(text, language)
                     if len(m[0]) >= 2 and any(char.isalnum() for char in m[0])
                     and any(char.isdigit() or char in "+-/.&·" for char in m[0])
                     and (m[0] not in _unit_keys or ("·" in m[0] and not re.search(r"\d[ \t]*$", text[:m.start()])))
                     and not (re.fullmatch(r"[A-Z]\d", m[0]) and re.match(r"[ \t]*=[ \t]*[A-Za-z0-9(]", text[m.end():]))]
            spoken, _ = normalize_notation(text, language, lexical_spans=names)
            # Post-normalization prose cleanup outside protected/dictionary spans (zero OOV on CJK/model '/', snake_case '_', short CLI flags '-r')
            if language == "zh":
                url_path_prot = protected_spans(spoken)
                dict_matches_post = list(self._dictionary_matches(spoken, language))
                multi_dict_prot = url_path_prot + [m.span() for m in dict_matches_post if len(m[0]) >= 2]
                # Residual Unicode superscript exponents after units/ions (2¹⁰, x⁻², (XᵀX)⁻¹):
                # skip URLs and multi-char dictionary entries (like ×10⁹/L), while allowing single-char ²/³ in x⁻²/U²/R!
                _SUP_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
                def _rep_sup(m):
                    if any(a <= m.start() and m.end() <= b for a, b in multi_dict_prot):
                        return m.group(0)
                    base, sup = m.group(1), m.group(2)
                    if sup == "⁻¹" and base in (")", "）"):
                        return f"{base}的逆"
                    asc = sup.translate(_SUP_MAP)
                    sign = "负" if asc.startswith("-") else ""
                    digits = asc.lstrip("+-")
                    if digits == "2" and not sign:
                        return f"{base}的平方"
                    if digits == "3" and not sign:
                        return f"{base}的立方"
                    return f"{base}的{sign}{_integer(int(digits), 'zh')}次方"
                spoken = re.sub(r"([A-Za-z0-9\u4e00-\u9fff)）])([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)", _rep_sup, spoken)
                url_path_prot = protected_spans(spoken)
                dict_matches_post = list(self._dictionary_matches(spoken, language))
                slash_prot = (
                    url_path_prot
                    + [m.span() for m in dict_matches_post if "/" in m[0]]
                )
                # Global slash replacement:
                # 1) Math division "/" after ")" or "平方"/"立方" in equation context ("p(x 给定 y)p(y) / p(x)", "U的平方/R") -> " 除以 "
                def _rep_math_div(m):
                    if any(a < m.end() and m.start() < b for a, b in slash_prot):
                        return m.group()
                    clause = re.split(r"[，,。；;！？!\n]", spoken[:m.start()])[-1]
                    if "=" in clause or "等于" in clause:
                        return " 除以 "
                    return "、"
                spoken = re.sub(r"(?:(?<=\))|(?<=平方)|(?<=立方))[ \t]*/[ \t]*(?=[A-Za-z0-9(\u4e00-\u9fff])", _rep_math_div, spoken)
                # 2) CJK/model/version slash lists ("开/关", "Ascend 910B/910C/910D", "D457/D455/D435i", "ADS 3.0/四点零")
                # while keeping URLs, file paths, and '/'-bearing dictionary entries (HTTP/2, I/O, ISO/IEC, SOME/IP) untouched!
                def _rep_slash(m):
                    if any(a < m.end() and m.start() < b for a, b in slash_prot):
                        return m.group()
                    return "、"
                spoken = re.sub(r"(?<=[\u4e00-\u9fffA-Za-z0-9])[ \t]*/[ \t]*(?=[\u4e00-\u9fffA-Za-z0-9])", _rep_slash, spoken)
                post_prot = (
                    protected_spans(spoken)
                    + [m.span() for m in self._dictionary_matches(spoken, language)]
                )
                def _clean_post(seg: str) -> str:
                    # Residual Unicode subscript digits & letters (x₀ -> x 零, Y帽ᵢ -> Y帽 I)
                    _SUB_ZH = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "零一二三四五六七八九")
                    _SUB_LET = {"ᵢ": " I ", "ⱼ": " J ", "ₖ": " K ", "ₙ": " N ", "ₓ": " X "}
                    seg = re.sub(r"[₀-₉]+", lambda m: " " + m.group(0).translate(_SUB_ZH) + " ", seg)
                    seg = re.sub(r"[ᵢⱼₖₙₓ]", lambda m: _SUB_LET[m.group(0)], seg)
                    # Residual math root/caret/division/dot/comparison/subtraction in partially parsed formulas
                    seg = re.sub(r"√(?=[A-Za-z0-9(\u4e00-\u9fff])", "根号下 ", seg)
                    def _rep_caret(m):
                        exp_s = m.group(1)
                        if exp_s == "2":
                            return "的平方"
                        if exp_s == "3":
                            return "的立方"
                        if exp_s.lstrip("+-").isdigit():
                            sign = "负" if exp_s.startswith("-") else ""
                            return f"的{sign}{_integer(int(exp_s.lstrip('+-')), 'zh')}次方"
                        return f"的 {exp_s.upper()} 次方"
                    seg = re.sub(r"(?<=[A-Za-z0-9\u4e00-\u9fff)）])\^([+-]?\d+|[A-Za-z])(?![A-Za-z0-9_])", _rep_caret, seg)
                    seg = re.sub(r"[ \t]+/[ \t]+", " 除以 ", seg)
                    seg = re.sub(r"[ \t]+·[ \t]+", " 乘以 ", seg)
                    seg = re.sub(r"[ \t]*<[ \t]*(?=[A-Za-z0-9(\u4e00-\u9fff])", " 小于 ", seg)
                    seg = re.sub(r"[ \t]*>[ \t]*(?=[A-Za-z0-9(\u4e00-\u9fff])", " 大于 ", seg)
                    seg = re.sub(r"(?<=[A-Za-z0-9\u4e00-\u9fff)）])[ \t]+-[ \t]+(?=[A-Za-z0-9\u4e00-\u9fff(（])", " 减 ", seg)
                    # Code snake_case & formula subscripts ("batch_size", "max_tokens", "top_p", "Y帽_i") -> natural space
                    seg = re.sub(r"(?<=[A-Za-z0-9\u4e00-\u9fff])_(?=[A-Za-z0-9])", " ", seg)
                    # Short CLI flags ("pip install -r") -> clean space (avoid OOV '-')
                    seg = re.sub(r"(?<=[ \t])-(?=[A-Za-z](?:\b|(?=[ \t])))", "", seg)
                    # Strip residual Chinese official-doc hexagonal brackets 〔〕 (OOV in vocab)
                    seg = seg.replace("〔", "").replace("〕", "")
                    return seg
                out_p, last_p = [], 0
                for a, b in sorted(post_prot):
                    if b <= last_p:
                        continue
                    a = max(a, last_p)
                    out_p.extend((_clean_post(spoken[last_p:a]), spoken[a:b]))
                    last_p = b
                out_p.append(_clean_post(spoken[last_p:]))
                spoken = "".join(out_p)
            elif language == "en":
                post_prot_en = (
                    protected_spans(spoken)
                    + [m.span() for m in self._dictionary_matches(spoken, language)]
                )
                out_e, last_e = [], 0
                for a, b in sorted(post_prot_en):
                    if b <= last_e:
                        continue
                    a = max(a, last_e)
                    out_e.extend((re.sub(r"(?<=[A-Za-z0-9])_(?=[A-Za-z0-9])", " ", spoken[last_e:a]), spoken[a:b]))
                    last_e = b
                out_e.append(re.sub(r"(?<=[A-Za-z0-9])_(?=[A-Za-z0-9])", " ", spoken[last_e:]))
                spoken = "".join(out_e)
        return text, spoken, language

    def convert(self, text, language="auto"):
        source, spoken, language = self._prepare_text(text, language)
        return self._phonemize(spoken, language, source)

    def iter_phonemes(self, text, language="auto"):
        """Normalize the full request once; defer tail G2P until its turn."""
        source, spoken, language = self._prepare_text(text, language)
        matches = list(self._dictionary_matches(spoken, language))
        protected = self._literal_spans(spoken) + [match.span() for match in matches]
        clause = language not in ("en", "es") or (language == "es" and any(
            match.lastgroup in self._opening_clause_terms for match in matches))
        parts = first_sentence_parts(spoken, protected, clause=clause,
                                     clause_words=7 if language == "fr" else 4)
        prepared_parts = []
        if language in ("en", "ja", "de", "ru", "th") and len(parts) == 2 and len(spoken) <= 120:
            prepared_parts = [self._phonemize(part, language, source) for part in parts]
            joined = re.sub(r"\s+", " ", " ".join(prepared_parts)).strip()
            # Preserve punctuation while avoiding a second inference for a short request.
            if len(joined) <= 120:
                yield joined
                return

        def part_phones(index):
            return prepared_parts[index] if prepared_parts else self._phonemize(parts[index], language, source)

        if language == "en":
            # Keep first-sentence context; prepare the remainder after first PCM.
            first = part_phones(0)
            chunks = sentence_phoneme_chunks(first, pack_tail=True)
            if len(chunks) > 1:
                yield chunks[0]
                tail = " ".join(chunks[1:])
            else:
                yield first
                tail = ""
            if len(parts) > 1:
                tail += " " + part_phones(1)
            if tail.strip():
                yield tail
            return
        if (language == "zh" and len(spoken) <= 32 and not _LATIN.search(spoken)
                and parts[0].rstrip().endswith((",", "，", "、"))):
            # Keep the opening comma or list separator inside a short phrase.
            yield self._phonemize(spoken, language, source)
            return
        if language in ("fr", "es"):
            phones = [self._phonemize(part, language, source) for part in parts]
            joined = re.sub(r"\s+", " ", " ".join(phones)).strip()
            # A dictionary hint must not split an otherwise single short request.
            yield from [joined] if len(joined) <= 220 else phones
            return
        for index, part in enumerate(parts):
            if language != "th" or index:
                yield part_phones(index)
                continue
            # Prepare Thai phrases lazily, retaining the existing acoustic chunks.
            # More than one chunk of lookahead fixes its original first boundary.
            pending, cursor = [], 0
            for match in re.finditer(r"\s+", part):
                end = match.end()
                if part[end:].startswith("ๆ") or any(start < end < stop for start, stop in protected):
                    continue
                pending.append(self._phonemize(part[cursor:end], language, source))
                cursor = end
                prepared = re.sub(r"\s+", " ", " ".join(pending)).strip()
                if len(prepared) > 220:
                    head, *tail = sentence_phoneme_chunks(prepared)
                    yield head
                    rest = self._phonemize(part[cursor:], language, source)
                    yield " ".join([*tail, rest])
                    break
            else:
                pending.append(self._phonemize(part[cursor:], language, source))
                yield " ".join(pending)

    def _phonemize(self, spoken, language, source_text):
        with self._lock:
            protected = self._literal_spans(spoken)
            addr_protected = [(m.start(), m.end()) for m in _address_matches(spoken)]
            matches = [match for match in self._dictionary_matches(spoken, language)
                       if not any(match.start() < end and match.end() > start
                                  for start, end in protected)
                       or (any(match.start() <= start and end <= match.end()
                               for start, end in protected)
                           and not any(match.start() < end and match.end() > start
                                       for start, end in addr_protected))
                       or (language in self._filename_languages[match.lastgroup]
                           and spoken[match.start()-1:match.start()] == "."
                           and any(match.end() == end for _, end in protected))]
            cursor, parts = 0, []

            def expand_literals(value, offset):
                # A dictionary suffix must not discard the enclosing filename.
                spans = [(max(0, start-offset), min(len(value), end-offset))
                         for start, end in protected
                         if start < offset+len(value) and end > offset]
                return self._expand_literal_symbols(value, language, spans)

            if language == "en":
                readings = []
                for match in matches:
                    end = match.end()
                    phones = self._native_entries[match.lastgroup].get(language, self._entries[match.lastgroup])
                    suffix = re.match(r"-\d+[A-Za-z]?(?![A-Za-z0-9_.-])", spoken[end:])
                    if suffix:
                        # A model suffix belongs to the hinted name: -82M in
                        # Kokoro-82M is a size label, not a negative quantity.
                        end += suffix.end()
                        phones += " " + self._english(suffix[0][1:])[0]
                    readings.append((match.start(), end, phones))
                readings += self._english_context_readings(spoken, protected + [match.span() for match in matches], source_text)
                for start, end, phones in sorted(readings):
                    parts.extend((expand_literals(spoken[cursor:start], cursor),
                                  "[" + spoken[start:end] + "](/" + phones + "/)"))
                    cursor = end
                parts.append(expand_literals(spoken[cursor:], cursor))
                return self._english("".join(parts))[0]

            compounds = []
            for word in re.finditer(_LATIN_WORD, spoken):
                if "-" not in word[0] or any(word.start() < end and word.end() > start for start, end in protected):
                    continue
                hits = [match for match in matches if word.start() <= match.start() and match.end() <= word.end()]
                if not hits or any(match.span() == word.span() for match in hits):
                    continue
                if (language in ("zh", "ja", "ru", "th")
                        or re.fullmatch(r"[A-Za-z]+\d+-TTS", word[0])
                        or re.search(r"-\d+[A-Za-z]?$", word[0])):
                    # In Chinese, hyphenated compounds containing digits (e.g. A100-80G, H100-80G, GPT-4o-mini)
                    # must NOT be routed through English G2P (which leaks English numbers like "one hundred eighty").
                    if language == "zh" and re.search(r"\d", word[0]):
                        seg_ph = " ".join(self.convert(seg, "zh") for seg in word[0].split("-") if seg)
                        compounds.append((word.start(), word.end(), seg_ph))
                    else:
                        # Keep the whole English compound in one G2P call.  Splitting
                        # F5-TTS at TTS leaves a dangling hyphen in the native branch.
                        compounds.append((word.start(), word.end(), self.convert(word[0], "en")))
                    matches = [match for match in matches if match not in hits]
            readings = sorted([(match.start(), match.end(),
                                self._native_entries[match.lastgroup].get(language, self._entries[match.lastgroup]))
                               for match in matches] + compounds)

            def plain(value, offset, following=""):
                value = expand_literals(value, offset)
                pieces = _LATIN.split(value) if language in ("zh", "ja", "ru", "th") else [value]
                for piece in pieces:
                    if piece.strip():
                        lang = "en" if language in ("zh", "ja", "ru", "th") and _LATIN.fullmatch(piece) else language
                        if language == "zh" and lang == "en":
                            stripped = piece.strip()
                            if re.fullmatch(r"[A-Za-z]", stripped):
                                phones = self._english.lexicon.get_NNP(stripped.upper())[0]
                            elif re.fullmatch(r"[A-Za-z](?:[ \t]+[A-Za-z])+", stripped):
                                phones = " ".join(self._english.lexicon.get_NNP(ch.upper())[0] for ch in stripped.split())
                            else:
                                phones = self._native(piece, lang)
                        else:
                            phones = self._native(piece, lang)
                        if following and (lang in self._unstressed_linkers or lang in self._mandatory_liaisons):
                            linker = re.search(r'''([^\W\d_]+)[\s"“«(]*$''', piece)
                            if linker:
                                word = linker[1].lower()
                                unstressed = word in self._unstressed_linkers.get(lang, ())
                                liaison = self._mandatory_liaisons.get(lang, {}).get(word, "")
                                if (following.lstrip(" ˈˌ")[:1] not in _VOWEL_ONSETS
                                        or piece[linker.start(1)+len(linker[1]):].strip()):
                                    liaison = ""
                                def connect(match):
                                    token = match[1].replace("ˈ", "").replace("ˌ", "") if unstressed else match[1]
                                    if liaison and not token.endswith(liaison):
                                        token += liaison
                                    return token + match[2]
                                # Keep weak words and mandatory links across dictionary insertions.
                                phones = re.sub(r'''([^\s"“”«»()]+)([\s"“”«»()]*)$''', connect, phones)
                        parts.append(phones)

            for start, end, phones in readings:
                prefix = spoken[cursor:start]
                clitic = re.search(r"(?<!\w)([lLdD])['’]$", prefix) if language == "fr" else None
                # Elided l'/d' attach to the name; do not spell them as letters.
                plain(prefix[:clitic.start()] if clitic else prefix, cursor, following=phones)
                parts.append((clitic[1].lower() if clitic else "") + phones)
                cursor = end
            plain(spoken[cursor:], cursor)
            return " ".join(parts)
