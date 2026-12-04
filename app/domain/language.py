"""Extensible multi-language pipeline.

Architecture:
  Layer 1 (script): fast, no dependencies. Splits by writing system.
  Layer 2 (latin):  for Latin script, decide Persian (pinglish) vs English.
                    - Pinglish word list (only non-English words)
                    - English common-word list
                    - Optional model (lingua / langdetect) if installed
  Layer 3 (fallback): return None → LLM decides.

Adding a new language:
  - Add its script pattern in `_SCRIPT_PATTERNS`
  - Register a disambiguator for its script (if ambiguous)
"""

from __future__ import annotations

import re
from enum import Enum
from functools import lru_cache


class Language(str, Enum):
    PERSIAN = "Persian"
    ENGLISH = "English"
    # future: ARABIC = "Arabic", TURKISH = "Turkish", GERMAN = "German", ...


# ───────────────────────── Layer 1: Script detection ─────────────────────────

_SCRIPT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("arabic", re.compile(r"[\u0600-\u06FF]")),
    ("latin",  re.compile(r"[A-Za-z]")),
    # future: ("cyrillic", re.compile(r"[\u0400-\u04FF]")),
]


def _count_scripts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name, pat in _SCRIPT_PATTERNS:
        n = len(pat.findall(text))
        if n:
            counts[name] = n
    return counts


# ───────────────────────── Layer 2: Latin disambiguation ─────────────────────────

# Pinglish words — only NON-English words.
_PINGLISH = re.compile(
    r"\b(salam|salamat|chetori|chetour|khobi|khobam|merci|mamnoon|mamnun|khoda|hafez|"
    r"bia|boro|bebin|begam|begoo|kodom|chand|chera|koja|shoma|esm|khoob|"
    r"bozorg|koochak|bale|khaste|nist|hast|darim|nadarim|mikhay|mikham|mikhad|"
    r"migi|mige|befrest|shenidam|didam|raftam|oomadam|bashe|misham|"
    r"chikar|mibinam|mifahmam|nemifahmam|midanam|nemidanam|"
    r"mifahmi|mifahme|kojash|kodoom|cheghadr|chegadr|"
    r"chi|man|to|oo|ma|shoma|key|na|bad|are|arey|areh)\b",
    re.I,
)

# Common English words — strong signal that this is English.
_EN_COMMON = re.compile(
    r"\b(the|a|an|is|are|was|were|be|been|being|am|"
    r"have|has|had|do|does|did|will|would|can|could|should|may|might|must|"
    r"i|you|he|she|it|we|they|me|him|her|us|them|"
    r"my|your|his|its|our|their|this|that|these|those|"
    r"and|or|but|if|then|because|so|not|no|yes|"
    r"what|where|when|who|why|how|which|whose|whom|"
    r"hello|hi|hey|thanks|thank|please|sorry|"
    r"good|bad|great|fine|okay|ok|"
    r"want|need|like|love|know|think|go|come|get|make|"
    r"learn|teach|speak|read|write|say|tell|ask|answer|question|word|sentence|"
    r"explain|mean|meaning|translate|translation|"
    r"course|price|cost|child|children|kid|son|daughter|parent|"
    r"enroll|register|much|many|much|nice|beautiful|help)\b",
    re.I,
)


@lru_cache(maxsize=1)
def _get_lingua_detector():
    """Lazy-load a language-ID model if available."""
    try:
        from lingua import Language as L, LanguageDetectorBuilder
        return LanguageDetectorBuilder.from_languages(
            L.PERSIAN, L.ENGLISH
        ).build()
    except ImportError:
        pass
    try:
        from langdetect import DetectorFactory
        DetectorFactory.seed = 0
        return "langdetect"
    except ImportError:
        return None


def _disambiguate_latin(text: str) -> Language | None:
    """Given Latin-script text, decide Persian (pinglish) vs English vs unknown."""
    pinglish_hits = len(_PINGLISH.findall(text))
    english_hits = len(_EN_COMMON.findall(text))

    # Strong English signal → English wins.
    if english_hits >= 2 and english_hits > pinglish_hits:
        return Language.ENGLISH

    # Strong Pinglish signal → Persian wins.
    if pinglish_hits >= 2 and pinglish_hits > english_hits:
        return Language.PERSIAN

    # Single pinglish word with no English signal → likely pinglish.
    if pinglish_hits >= 1 and english_hits == 0:
        return Language.PERSIAN

    # Single English word with no pinglish signal → English.
    if english_hits >= 1 and pinglish_hits == 0:
        return Language.ENGLISH

    # Ambiguous → try model (if installed)
    detector = _get_lingua_detector()
    if detector == "langdetect":
        try:
            from langdetect import detect as _detect
            code = _detect(text)
            return {"fa": Language.PERSIAN, "en": Language.ENGLISH}.get(code)
        except Exception:
            return None
    if detector is not None:
        try:
            from lingua import Language as L
            lang = detector.detect_language_of(text)
            return {
                L.PERSIAN: Language.PERSIAN,
                L.ENGLISH: Language.ENGLISH,
            }.get(lang)
        except Exception:
            return None

    # No model available → let LLM decide
    return None


# ───────────────────────── Public API ─────────────────────────

def detect_language(text: str) -> str | None:
    result = detect_language_enum(text)
    return result.value if result else None


def detect_language_enum(text: str) -> Language | None:
    if not text:
        return Language.PERSIAN

    counts = _count_scripts(text)
    total = sum(counts.values())

    if total < 3:
        return None
    if not counts:
        return None

    arabic_n = counts.get("arabic", 0)
    latin_n = counts.get("latin", 0)

    # Both scripts present
    if arabic_n and latin_n:
        if arabic_n >= latin_n:
            return Language.PERSIAN
        # Latin dominant → check if it's pinglish
        latin_result = _disambiguate_latin(text)
        return latin_result or Language.ENGLISH

    if arabic_n:
        return Language.PERSIAN

    if latin_n:
        return _disambiguate_latin(text)

    return None
