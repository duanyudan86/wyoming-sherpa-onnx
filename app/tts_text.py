"""Lightweight pure-Python text normalization and streaming sentence splitting for TTS."""

from __future__ import annotations

import re
from typing import Callable

_CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|~~)(.+?)\1")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}(?:#{1,6}|>|[-*+])\s+")
_MULTI_DOT_RE = re.compile(r"\.{3,}|…+")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")

# Chinese spoken number helpers
_ZH_DIGITS = "零一二三四五六七八九"
_ZH_SMALL_UNITS = ("", "十", "百", "千")
_ZH_BIG_UNITS = ("", "万", "亿", "兆")

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)")

_SIGNED_NUM = r"[+-]?\d+(?:\.\d+)?"
_RANGE_SEP = r"(?:\s*(?:~|～|—)\s*|\s*-\s*)"
_UNIT_ALT = r"(?:km/h|m/s|kWh|kW|km|cm|mm|kg|mg|ml|mL|dB|Hz|kHz|GHz|MHz|GB|MB|KB|TB|°|m|g|L|V|A|W)"

# Range expressions matched BEFORE single-value rules so "18-26℃" isn't read as "十八零下二十六摄氏度"
_TEMP_RANGE_RE = re.compile(
    rf"(?<![A-Za-z0-9._/-])({_SIGNED_NUM})\s*(?:°C|℃|摄氏度)?{_RANGE_SEP}({_SIGNED_NUM})\s*(?:°C|℃|摄氏度)"
)
_FAHRENHEIT_RANGE_RE = re.compile(
    rf"(?<![A-Za-z0-9._/-])({_SIGNED_NUM})\s*(?:°F|℉)?{_RANGE_SEP}({_SIGNED_NUM})\s*(?:°F|℉)"
)
_PERCENT_RANGE_RE = re.compile(
    rf"(?<![A-Za-z0-9._/-])({_SIGNED_NUM})\s*%?{_RANGE_SEP}({_SIGNED_NUM})\s*%"
)
_UNIT_RANGE_RE = re.compile(
    rf"(?<![A-Za-z0-9._/-])({_SIGNED_NUM})\s*(?:{_UNIT_ALT})?{_RANGE_SEP}({_SIGNED_NUM})\s*({_UNIT_ALT})(?![A-Za-z])"
)
_NUMBER_RANGE_RE = re.compile(
    rf"(?<![A-Za-z0-9._/-])({_SIGNED_NUM}){_RANGE_SEP}({_SIGNED_NUM})(?![A-Za-z0-9._/-]|\s*[-~～]\s*\d)"
)

_TEMP_RE = re.compile(rf"(?<![A-Za-z0-9._/-])({_SIGNED_NUM})\s*(?:°C|℃|摄氏度)")
_FAHRENHEIT_RE = re.compile(rf"(?<![A-Za-z0-9._/-])({_SIGNED_NUM})\s*(?:°F|℉)")
_PERCENT_RE = re.compile(rf"(?<![A-Za-z0-9._/-])({_SIGNED_NUM})\s*%")
_UNIT_RE = re.compile(
    rf"(?<![A-Za-z0-9._/-])({_SIGNED_NUM})\s*({_UNIT_ALT})(?![A-Za-z])"
)
_NUMBER_RE = re.compile(rf"(?<![A-Za-z0-9._/-])({_SIGNED_NUM})(?![A-Za-z0-9._/-])")
_LIST_MARKER_RE = re.compile(r"^\d{1,3}\.$")

_UNIT_MAP_ZH: dict[str, str] = {
    "km/h": "公里每小时",
    "m/s": "米每秒",
    "kWh": "千瓦时",
    "kW": "千瓦",
    "km": "公里",
    "cm": "厘米",
    "mm": "毫米",
    "kg": "公斤",
    "mg": "毫克",
    "ml": "毫升",
    "mL": "毫升",
    "dB": "分贝",
    "Hz": "赫兹",
    "kHz": "千赫兹",
    "MHz": "兆赫兹",
    "GHz": "吉赫兹",
    "GB": "G B",
    "MB": "M B",
    "KB": "K B",
    "TB": "T B",
    "°": "度",
    "m": "米",
    "g": "克",
    "L": "升",
    "V": "伏",
    "A": "安",
    "W": "瓦",
}

SENTENCE_END_CHARS = frozenset("。！？；.!?;")
CLAUSE_SPLIT_CHARS = frozenset("，,、：:")
CLOSING_QUOTE_CHARS = frozenset("\"'”’)]}）】》」』")


def _int_section_to_zh(section: int) -> str:
    """Convert 0..9999 to Chinese cardinal."""
    if section == 0:
        return ""
    parts: list[str] = []
    zero_pending = False
    for idx in range(3, -1, -1):
        divisor = 10**idx
        digit = (section // divisor) % 10
        if digit == 0:
            if parts:
                zero_pending = True
        else:
            if zero_pending:
                parts.append("零")
                zero_pending = False
            parts.append(_ZH_DIGITS[digit] + _ZH_SMALL_UNITS[idx])
    text = "".join(parts)
    if 10 <= section < 20 and text.startswith("一十"):
        text = text[1:]
    return text


def int_to_zh_cardinal(value: int) -> str:
    """Convert integer to natural Chinese cardinal reading."""
    if value == 0:
        return "零"
    negative = value < 0
    n = abs(value)
    if n >= 10**16:
        digits = "".join(_ZH_DIGITS[int(ch)] for ch in str(n))
        return ("负" + digits) if negative else digits

    sections: list[int] = []
    while n > 0:
        sections.append(n % 10000)
        n //= 10000

    parts: list[str] = []
    need_zero = False
    for idx in range(len(sections) - 1, -1, -1):
        sec = sections[idx]
        if sec == 0:
            if parts:
                need_zero = True
            continue
        sec_text = _int_section_to_zh(sec)
        if idx < len(sections) - 1 and sec < 1000:
            need_zero = True
        if need_zero and parts:
            parts.append("零")
        need_zero = False
        # Avoid "一十" inside higher sections like 100010 -> 十万零一十
        if parts and 10 <= sec < 20 and not sec_text.startswith("一十"):
            sec_text = "一" + sec_text
        parts.append(sec_text + _ZH_BIG_UNITS[idx])

    result = "".join(parts)
    return ("负" + result) if negative else result


def digits_to_zh(raw_digits: str) -> str:
    return "".join(_ZH_DIGITS[int(ch)] for ch in raw_digits if ch.isdigit())


def number_str_to_zh(raw: str, *, negative_word: str = "负") -> str:
    text = raw.strip()
    if not text:
        return ""
    sign_prefix = ""
    if text.startswith("-"):
        sign_prefix = negative_word
        text = text[1:]
    elif text.startswith("+"):
        text = text[1:]

    if "." in text:
        int_part, frac_part = text.split(".", 1)
        int_zh = int_to_zh_cardinal(int(int_part)) if int_part else "零"
        frac_zh = digits_to_zh(frac_part)
        return f"{sign_prefix}{int_zh}点{frac_zh}"

    # Leading-zero codes or long IDs/phone numbers read digit-by-digit
    if (len(text) > 1 and text.startswith("0")) or len(text) >= 7:
        return f"{sign_prefix}{digits_to_zh(text)}"
    return f"{sign_prefix}{int_to_zh_cardinal(int(text))}"


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def normalize_tts_text(text: str, *, enable_semantic_tn: bool = True) -> str:
    """Clean markdown/punctuation and apply lightweight ZH text normalization.

    Designed for general Home Assistant responses without heavy C++ dependencies
    like pynini/WeTextProcessing.
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""

    # Strip common Markdown formatting from LLM/HA responses
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_EMPHASIS_RE.sub(r"\2", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)

    # Normalize structural brackets and ellipses
    for left, right in (("【", "】"), ("〖", "〗"), ("『", "』"), ("「", "」")):
        cleaned = cleaned.replace(left, "“").replace(right, "”")
    cleaned = _MULTI_DOT_RE.sub("。", cleaned)
    cleaned = re.sub(r"\r\n?|\n+", "。", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()

    if enable_semantic_tn and has_cjk(cleaned):
        cleaned = _normalize_zh_expressions(cleaned)

    # Collapse redundant punctuation created by newline conversion
    cleaned = re.sub(r"([。！？；])[。]+", r"\1", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _normalize_zh_expressions(text: str) -> str:
    def _replace_date(match: re.Match[str]) -> str:
        y, m, d = match.group(1), int(match.group(2)), int(match.group(3))
        if 1 <= m <= 12 and 1 <= d <= 31:
            return f"{digits_to_zh(y)}年{int_to_zh_cardinal(m)}月{int_to_zh_cardinal(d)}日"
        return match.group(0)

    def _replace_time(match: re.Match[str]) -> str:
        hh, mm, ss = int(match.group(1)), int(match.group(2)), match.group(3)
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            return match.group(0)
        hour_text = "两点" if hh == 2 else f"{int_to_zh_cardinal(hh)}点"
        if ss is not None:
            ss_int = int(ss)
            if not (0 <= ss_int <= 59):
                return match.group(0)
            min_text = "零分" if mm == 0 else (f"零{int_to_zh_cardinal(mm)}分" if mm < 10 else f"{int_to_zh_cardinal(mm)}分")
            sec_text = f"零{int_to_zh_cardinal(ss_int)}秒" if 0 < ss_int < 10 else f"{int_to_zh_cardinal(ss_int)}秒"
            return f"{hour_text}{min_text}{sec_text}"
        if mm == 0:
            return f"{hour_text}整"
        if mm < 10:
            return f"{hour_text}零{int_to_zh_cardinal(mm)}分"
        return f"{hour_text}{int_to_zh_cardinal(mm)}分"

    def _replace_temp_range(match: re.Match[str]) -> str:
        low = number_str_to_zh(match.group(1), negative_word="零下")
        high = number_str_to_zh(match.group(2), negative_word="零下")
        return f"{low}到{high}摄氏度"

    def _replace_fahrenheit_range(match: re.Match[str]) -> str:
        low = number_str_to_zh(match.group(1), negative_word="零下")
        high = number_str_to_zh(match.group(2), negative_word="零下")
        return f"{low}到{high}华氏度"

    def _replace_percent_range(match: re.Match[str]) -> str:
        low = number_str_to_zh(match.group(1))
        high = number_str_to_zh(match.group(2))
        return f"百分之{low}到{high}"

    def _replace_unit_range(match: re.Match[str]) -> str:
        low = number_str_to_zh(match.group(1))
        high = number_str_to_zh(match.group(2))
        unit_zh = _UNIT_MAP_ZH.get(match.group(3), match.group(3))
        return f"{low}到{high}{unit_zh}"

    def _replace_number_range(match: re.Match[str]) -> str:
        low = number_str_to_zh(match.group(1))
        high = number_str_to_zh(match.group(2))
        return f"{low}到{high}"

    def _replace_temp(match: re.Match[str]) -> str:
        return f"{number_str_to_zh(match.group(1), negative_word='零下')}摄氏度"

    def _replace_fahrenheit(match: re.Match[str]) -> str:
        return f"{number_str_to_zh(match.group(1), negative_word='零下')}华氏度"

    def _replace_percent(match: re.Match[str]) -> str:
        return f"百分之{number_str_to_zh(match.group(1))}"

    def _replace_unit(match: re.Match[str]) -> str:
        unit_zh = _UNIT_MAP_ZH.get(match.group(2), match.group(2))
        return f"{number_str_to_zh(match.group(1))}{unit_zh}"

    def _replace_number(match: re.Match[str]) -> str:
        return number_str_to_zh(match.group(1))

    out = _ISO_DATE_RE.sub(_replace_date, text)
    out = _TIME_RE.sub(_replace_time, out)
    out = _TEMP_RANGE_RE.sub(_replace_temp_range, out)
    out = _FAHRENHEIT_RANGE_RE.sub(_replace_fahrenheit_range, out)
    out = _PERCENT_RANGE_RE.sub(_replace_percent_range, out)
    out = _UNIT_RANGE_RE.sub(_replace_unit_range, out)
    out = _NUMBER_RANGE_RE.sub(_replace_number_range, out)
    out = _TEMP_RE.sub(_replace_temp, out)
    out = _FAHRENHEIT_RE.sub(_replace_fahrenheit, out)
    out = _PERCENT_RE.sub(_replace_percent, out)
    out = _UNIT_RE.sub(_replace_unit, out)
    out = _NUMBER_RE.sub(_replace_number, out)
    return out


def _is_decimal_dot(text: str, index: int) -> bool:
    if text[index] != ".":
        return False
    prev_ok = index > 0 and text[index - 1].isdigit()
    next_ok = index + 1 < len(text) and text[index + 1].isdigit()
    return prev_ok and next_ok


def split_by_punctuation(text: str, boundary_chars: frozenset[str]) -> list[str]:
    """Split text at punctuation boundaries while keeping closing quotes attached."""
    pieces: list[str] = []
    start = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in boundary_chars and not _is_decimal_dot(text, i):
            end = i + 1
            while end < n and text[end] in CLOSING_QUOTE_CHARS:
                end += 1
            segment = text[start:end].strip()
            if segment:
                pieces.append(segment)
            start = end
            i = end
            continue
        i += 1
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def split_text_for_synthesis(
    text: str,
    *,
    count_tokens: Callable[[str], int],
    max_tokens: int = 75,
) -> list[str]:
    """Split arbitrary text into synthesis chunks within token budget."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return []
    safe_max = max(1, int(max_tokens))
    if count_tokens(cleaned) <= safe_max:
        return [cleaned]

    sentences = split_by_punctuation(cleaned, SENTENCE_END_CHARS) or [cleaned]
    slices: list[tuple[int, str]] = []
    for sentence in sentences:
        tok_count = count_tokens(sentence)
        if tok_count <= safe_max:
            slices.append((tok_count, sentence))
            continue
        clauses = split_by_punctuation(sentence, CLAUSE_SPLIT_CHARS) or [sentence]
        for clause in clauses:
            c_tokens = count_tokens(clause)
            if c_tokens <= safe_max:
                slices.append((c_tokens, clause))
                continue
            for piece in _split_by_token_budget(clause, count_tokens, safe_max):
                slices.append((count_tokens(piece), piece))

    chunks: list[str] = []
    current = ""
    current_tokens = 0
    for tok_count, seg in slices:
        if not current:
            current = seg
            current_tokens = tok_count
            continue
        if current_tokens + tok_count > safe_max:
            chunks.append(current.strip())
            current = seg
            current_tokens = tok_count
        else:
            sep = "" if (has_cjk(current[-1:]) or has_cjk(seg[:1])) else " "
            current = f"{current}{sep}{seg}"
            current_tokens = count_tokens(current)
    if current:
        chunks.append(current.strip())
    return chunks


def _split_by_token_budget(
    text: str,
    count_tokens: Callable[[str], int],
    max_tokens: int,
) -> list[str]:
    remaining = text.strip()
    pieces: list[str] = []
    while remaining:
        if count_tokens(remaining) <= max_tokens:
            pieces.append(remaining)
            break
        low, high = 1, len(remaining)
        best = 1
        while low <= high:
            mid = (low + high) // 2
            cand = remaining[:mid].strip()
            if not cand:
                low = mid + 1
                continue
            if count_tokens(cand) <= max_tokens:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        cut = best
        # Prefer splitting on space when slicing Latin words
        space_idx = remaining[:best].rfind(" ")
        if space_idx >= max(1, best // 2):
            cut = space_idx
        piece = remaining[:cut].strip()
        if not piece:
            piece = remaining[:best].strip()
            cut = best
        pieces.append(piece)
        remaining = remaining[cut:].strip()
    return pieces


class StreamingSentenceSplitter:
    """Incrementally detects sentence boundaries from streamed text chunks."""

    def __init__(self, min_sentence_chars: int = 4) -> None:
        self._buffer = ""
        self._min_sentence_chars = max(1, int(min_sentence_chars))

    def add_chunk(self, chunk: str) -> list[str]:
        if not chunk:
            return []
        self._buffer += chunk
        emitted: list[str] = []
        search_from = 0
        while True:
            split_idx = self._find_split_index(self._buffer, start=search_from)
            if split_idx < 0:
                break
            candidate = self._buffer[:split_idx].strip()
            rest = self._buffer[split_idx:]
            punc_idx = split_idx - 1
            while punc_idx > 0 and self._buffer[punc_idx] in CLOSING_QUOTE_CHARS:
                punc_idx -= 1
            punc_char = self._buffer[punc_idx]

            is_short_weak = (
                len(candidate) < self._min_sentence_chars
                and punc_char not in "\n。！？!?"
            )
            is_list_prefix = punc_char == "." and bool(_LIST_MARKER_RE.fullmatch(candidate))
            if is_short_weak or is_list_prefix:
                # Advance past short prefix dots/semicolons (e.g. "1. ", "Mr.", "OK.")
                # so later sentence boundaries in the buffer are still discovered.
                search_from = split_idx
                continue

            self._buffer = rest.lstrip()
            search_from = 0
            if candidate:
                emitted.append(candidate)
        return emitted

    def finish(self) -> str:
        tail = self._buffer.strip()
        self._buffer = ""
        return tail

    def _find_split_index(self, text: str, start: int = 0) -> int:
        n = len(text)
        for i in range(max(0, start), n):
            ch = text[i]
            if ch == "\n":
                return i + 1
            if ch in SENTENCE_END_CHARS:
                if _is_decimal_dot(text, i):
                    continue
                # Avoid splitting on trailing '.' after a digit until next char proves it's not a decimal
                if ch == "." and i == n - 1 and i > 0 and text[i - 1].isdigit():
                    return -1
                end = i + 1
                while end < n and text[end] in CLOSING_QUOTE_CHARS:
                    end += 1
                return end
        return -1
