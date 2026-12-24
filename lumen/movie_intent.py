"""Small, deterministic vocabulary for local single-clip generation.

This is not a general natural-language editor. Every instruction must match one
of the supported options or an understood phrase for generating the clip.
Unknown text is rejected rather than silently dropping instructions.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata


DEFAULT_SECONDS = 30
MAX_SECONDS = 3600
MAX_PROMPT_LENGTH = 400


class MovieIntentError(ValueError):
    """A stable code for UI translation; never includes raw user input."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class MovieIntent:
    seconds: int = DEFAULT_SECONDS
    orientation: str = 'keep'
    captions: bool = False


_DIGITS = dict(zip('零一二三四五六七八九', range(10))) | {'〇': 0, '两': 2, '兩': 2}
_ZH_VALUE = r'[零〇一二两兩三四五六七八九十百]+'
_NUMBER = rf'(?:[0-9]+(?:\.[0-9]+)?|{_ZH_VALUE})'
_MIN = r'(?:分鐘|分钟|分(?!钟|鐘)|minutes?\b|mins?\b|m(?![a-z]))'
_SEC = r'(?:秒(?:钟|鐘)?|seconds?\b|secs?\b|s\b)'
_DURATION = re.compile(
    rf'(?<![a-z0-9.\-+])(?:'
    rf'(?P<half>半)\s*(?:分鐘|分钟|分(?!钟|鐘))'
    rf'|(?P<minutes>{_NUMBER})\s*(?:-\s*)?{_MIN}(?:\s*(?P<tail>半)|\s*(?P<extra>{_NUMBER})\s*(?:-\s*)?{_SEC})?'
    rf'|(?P<seconds>{_NUMBER})\s*(?:-\s*)?{_SEC})'
)
_ORIENTATION = {
    'portrait': re.compile(r'(?<![0-9:])9\s*[:比]\s*16(?![0-9:])|(?:竖|豎|縱|纵|直)(?:屏|版|向|式)|\b(?:portrait|vertical)\b'),
    'landscape': re.compile(r'(?<![0-9:])16\s*[:比]\s*9(?![0-9:])|横[屏版向式]|橫[屏版向式]|\b(?:landscape|horizontal)\b'),
    'keep': re.compile(r'(?:保留|保持|维持|維持|沿用)?原(?:始)?(?:视频|影片|片段|畫面|画面)?(?:比例|画幅|畫幅)|'
                       r'\b(?:keep|retain|use)\s+(?:the\s+)?(?:original|source)\s+(?:aspect(?:\s+ratio)?|format|framing)\b'),
}
_CAPTION_NOUN = r'(?:字幕|captions?\b|subtitles?\b)'
_NEGATIVE_CAPTIONS = re.compile(
    rf'(?:不需要|不想要|不想|不用|无需|無需|不要|别|別|不|取消|关闭|關閉|无|無)'
    rf'\s*(?:自动|自動)?\s*(?:添加|生成|加上|加|用|显示|顯示)?\s*(?:自动|自動)?\s*{_CAPTION_NOUN}'
    rf'|{_CAPTION_NOUN}\s*(?:不要加|不需要|不用加|不用|不要|关闭|關閉)'
    rf'|\b(?:no|without|omit|disable|skip)\s+(?:auto(?:matic)?\s+)?{_CAPTION_NOUN}'
    rf'|\b(?:do not|don.t)\s+(?:add|generate|include|use)\s+(?:auto(?:matic)?\s+)?{_CAPTION_NOUN}'
    rf'|\b{_CAPTION_NOUN}\s+off\b'
)
_POSITIVE_CAPTIONS = re.compile(
    rf'(?:自动|自動)?\s*(?:添加|生成|加上|加|带上|帶上|带|帶|要|配上|配|启用|啟用|开启|開啟|打开|打開)?'
    rf'\s*(?:自动|自動)?\s*{_CAPTION_NOUN}(?:\s*(?:开启|開啟|打开|打開|加上|要)|\s+on\b)?'
)
_POSITIVE_CAPTIONS_EN = re.compile(
    r'\b(?:(?:add|generate|include|enable|with|use)\s+)?'
    r'(?:auto(?:matic)?(?:ally)?[\s-]+)?(?:captions?|subtitles?)\b(?:\s+on\b)?'
)
_ZH_ACTION = re.compile(r'剪(?:辑|輯|片|视频|視頻)?|(?:创建|建立|制作|製作|生成|输出|輸出|做成|做個|做个|做)(?!字)')
_EN_ACTION = re.compile(r'\b(?:make|create|generate|produce|cut|edit)\b')
# These are only syntactic glue. Don't add a word here if accepting it would
# imply an operation the renderer doesn't perform (crop targeting, music, etc.).
_ZH_GLUE = re.compile(
    r'请帮我|請幫我|请你|請你|帮我|幫我|帮忙|幫忙|麻烦|麻煩|拜托|拜託|'
    r'这个|這個|这段|這段|这条|這條|一下|要一个|要一個|一个|一個|一段|一条|一條|'
    r'短视频|短影片|短視頻|小视频|小視頻|片段|素材|视频|視頻|影片|成片|时长|時長|长度|長度|画幅|畫幅|'
    r'差不多|大约|大約|大概|左右|约|約|'
    r'然后|然後|同时|同時|并且|並且|并|並|和|再|的|成|把|请|請|给|給|我|为|為|个|個|'
    r'用|要|做|吧|就|行|谢谢|謝謝|下'
)
_EN_GLUE = re.compile(
    r'\b(?:please|could|can|you|me|a|an|the|this|my|clip|video|short|'
    r'into|to|for|of|is|be|with|and|then|around|about|roughly|long|'
    r'duration|using|thanks|aspect|ratio|format|version|output)\b'
)
_PUNCT = re.compile(r'[\s,，.!！?？;；:：\-、。()（）]+')


def _normalize(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError('movie intent must be text')
    if len(text) > MAX_PROMPT_LENGTH:
        raise MovieIntentError('too_long')
    text = unicodedata.normalize('NFKC', text).casefold().strip()
    if len(text) > MAX_PROMPT_LENGTH:
        raise MovieIntentError('too_long')
    if not _PUNCT.sub('', text):
        raise MovieIntentError('empty')
    if any(unicodedata.category(c).startswith('C') and c not in '\t\r\n' for c in text):
        raise MovieIntentError('unsupported')
    return text


def _number(value: str) -> Decimal:
    if value[0].isascii():
        if len(value) > 10:
            raise MovieIntentError('invalid_duration')
        return Decimal(value)
    if len(value) > 5:
        raise MovieIntentError('invalid_duration')
    if all(ch in _DIGITS for ch in value):
        return Decimal(''.join(str(_DIGITS[ch]) for ch in value))
    match = re.fullmatch(r'(?:(?P<hundred>[一二两兩三四五六七八九])百)?'
                         r'(?:(?P<ten>[一二两兩三四五六七八九])?十)?'
                         r'(?:[零〇]?(?P<one>[一二两兩三四五六七八九]))?', value)
    if (not match or not ('百' in value or '十' in value) or
            (match['one'] and '百' in value and '十' not in value and
             '零' not in value and '〇' not in value)):
        raise MovieIntentError('invalid_duration')
    return Decimal(100 * _DIGITS.get(match['hundred'], 0)
                   + (10 * _DIGITS.get(match['ten'], 1) if '十' in value else 0)
                   + _DIGITS.get(match['one'], 0))


def _seconds(match: re.Match) -> int:
    if match['half']:
        total = Decimal(30)
    elif match['minutes']:
        total = 60 * _number(match['minutes'])
        if match['tail']:
            total += 30
        if match['extra']:
            extra = _number(match['extra'])
            if not 0 <= extra < 60:
                raise MovieIntentError('invalid_duration')
            total += extra
    else:
        total = _number(match['seconds'])
    if not 1 <= total <= MAX_SECONDS or total != total.to_integral_value():
        raise MovieIntentError('invalid_duration')
    return int(total)


def _take(pattern, text, interpret=None):
    values = []

    def replace(match):
        if interpret is not None:
            values.append(interpret(match))
        else:
            values.append(True)
        return ' '

    return pattern.sub(replace, text), values


def parse_movie_intent(text: str) -> MovieIntent:
    rest = _normalize(text)
    rest, durations = _take(_DURATION, rest, _seconds)
    orientations = set()
    for orientation, pattern in _ORIENTATION.items():
        rest, found = _take(pattern, rest)
        if found:
            orientations.add(orientation)
    rest, neg = _take(_NEGATIVE_CAPTIONS, rest)
    # Match English action with its caption noun before the bare-noun fallback
    # can consume just the noun and leave the action as an unknown instruction.
    rest, pos = _take(_POSITIVE_CAPTIONS_EN, rest)
    rest, pos_zh = _take(_POSITIVE_CAPTIONS, rest)
    pos += pos_zh
    if len(set(durations)) > 1:
        raise MovieIntentError('conflicting_duration')
    if len(orientations) > 1:
        raise MovieIntentError('conflicting_orientation')
    if neg and pos:
        raise MovieIntentError('conflicting_captions')
    rest, zh_actions = _take(_ZH_ACTION, rest)
    rest, en_actions = _take(_EN_ACTION, rest)
    if _PUNCT.sub('', _EN_GLUE.sub(' ', _ZH_GLUE.sub(' ', rest))):
        raise MovieIntentError('unsupported' if durations or orientations or neg or pos or zh_actions or en_actions
                               else 'unrecognized')
    if not (durations or orientations or neg or pos or zh_actions or en_actions):
        raise MovieIntentError('unrecognized')
    return MovieIntent(durations[0] if durations else DEFAULT_SECONDS,
                       next(iter(orientations), 'keep'), bool(pos))



def movie_duration(text):
    """Recognize the same bounded durations in a free-form visual request."""
    values = {_seconds(match) for match in _DURATION.finditer(unicodedata.normalize('NFKC', text).casefold())}
    if len(values) > 1:
        raise MovieIntentError('conflicting_duration')
    return next(iter(values), None)


def visual_constraints(text):
    normalized = unicodedata.normalize('NFKC', text).casefold()
    orientations = {key for key, pattern in _ORIENTATION.items() if pattern.search(normalized)}
    if len(orientations) > 1 or re.search(r'方形|正方|1:1|\bsquare\b', normalized):
        raise MovieIntentError('conflicting_orientation')
    if _POSITIVE_CAPTIONS.search(_NEGATIVE_CAPTIONS.sub(' ', normalized)):
        raise MovieIntentError('unsupported')
    return movie_duration(normalized), next(iter(orientations), None)
