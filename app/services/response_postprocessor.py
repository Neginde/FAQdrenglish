"""Post-process LLM output and handle social messages directly.

Social messages (greetings, how-are-you, thanks, goodbyes) are answered
from a curated list — no LLM call, no RAG, no support hint.

This is necessary because `aya-expanse:8b` cannot reliably distinguish
small talk from real questions, and tends to echo the user's greeting
or append RAG results.
"""

from __future__ import annotations

import re
from typing import Literal

from app.core.logging import get_logger

log = get_logger("postprocessor")

SocialKind = Literal["greeting", "how_are_you", "thanks", "goodbye", "farewell"]


# ─────────────────────────────────────────────────────────
# Social message detection
# ─────────────────────────────────────────────────────────

_GREETING = re.compile(
    r"^\s*(?:سلام|درود|سلام علیکم|صبح بخیر|ظهر بخیر|عصر بخیر|شب بخیر|"
    r"hi|hello|hey|good morning|good afternoon|good evening|greetings)"
    r"\s*[!.,?؟،؛۔]?\s*$",
    re.IGNORECASE,
)

_HOW_ARE_YOU = re.compile(
    r"^\s*(?:چطوری|چطورید|خوبی|خوبید|چه خبر|چه خبرا|حالت چطوره|حالتون چطوره|"
    r"احوالت چطوره|احوالتون چطوره|خوبی تو|سلامت باشی|"
    r"how are you|how's it going|how are things|how do you do|what's up|sup)"
    r"\s*[!.,?؟،؛۔]?\s*$",
    re.IGNORECASE,
)

_THANKS = re.compile(
    r"^\s*(?:ممنون|مرسی|ممنونم|مرسیم|دستت درد نکنه|لطف کردی|لطف کردید|"
    r"thanks|thank you|thanks a lot|thx|ty|appreciate it)"
    r"\s*[!.,?؟،؛۔]?\s*$",
    re.IGNORECASE,
)

_GOODBYE = re.compile(
    r"^\s*(?:خداحافظ|خدافظ|خدا نگهدار|بای|فعلا|فعلاً|می‌روم|میرم|"
    r"bye|goodbye|see you|see ya|take care|later)"
    r"\s*[!.,?؟،؛۔]?\s*$",
    re.IGNORECASE,
)

_FAREWELL = re.compile(
    r"^\s*(?:شب بخیر|شبت بخیر|روز خوبی داشته باشی|good night|have a good day|have a nice day)"
    r"\s*[!.,?؟،؛۔]?\s*$",
    re.IGNORECASE,
)


def detect_social(message: str) -> SocialKind | None:
    """Return the social kind if the message is pure small talk, else None."""
    m = message.strip()
    if not m:
        return None
    # Priority: how_are_you > thanks > goodbye > farewell > greeting
    # (because "سلام چطوری" would match both — but we only want pure single-intent)
    if _HOW_ARE_YOU.match(m):
        return "how_are_you"
    if _THANKS.match(m):
        return "thanks"
    if _GOODBYE.match(m):
        return "goodbye"
    if _FAREWELL.match(m):
        return "farewell"
    if _GREETING.match(m):
        return "greeting"
    return None


# ─────────────────────────────────────────────────────────
# Curated social responses (rotated for variety)
# ─────────────────────────────────────────────────────────

_RESPONSES: dict[SocialKind, dict[str, list[str]]] = {
    "greeting": {
        "Persian": [
            "سلام! خوش اومدی 😊 چه سوالی درباره دکتر اینگیلیش داری؟",
            "سلام! 😊 در خدمتم. چه کمکی می‌تونم بکنم؟",
            "سلام! خوشحالم که اینجایی 🌟 چه سوالی درباره دوره‌ها یا آکادمی داری؟",
            "درود! 😊 آماده‌ام کمکت کنم. چی می‌خوای بدونی؟",
        ],
        "English": [
            "Hi there! 😊 What would you like to know about Dr English Academy?",
            "Hello! 😊 How can I help you today?",
            "Hi! 🌟 Ask me anything about our courses or the academy.",
            "Hey there! 😊 What can I help you with?",
        ],
    },
    "how_are_you": {
        "Persian": [
            "خوبم، ممنون! 😊 چه کمکی از دستم برمیاد؟",
            "عالیم، مرسی که پرسیدی! 😊 چه سوالی داری؟",
            "همه چیز خوبه، ممنون! 🌟 چطور می‌تونم کمکت کنم؟",
            "خوبم و سرحال! 😊 تو چطوری؟ چه کمکی می‌تونم بکنم؟",
        ],
        "English": [
            "I'm doing great, thanks for asking! 😊 How can I help you today?",
            "All good here, thanks! 😊 What can I do for you?",
            "Feeling great, thank you! 🌟 How can I assist you?",
            "I'm wonderful, thanks! 😊 What would you like to know?",
        ],
    },
    "thanks": {
        "Persian": [
            "خواهش می‌کنم! 😊 اگر سوال دیگه‌ای داری، در خدمتم.",
            "قابلی نداشت! 🌟 هر وقت سوالی داشتی، بپرس.",
            "خواهش می‌کنم! 😊 خوشحالم که کمکی کردم.",
            "لطف داری! 😊 در خدمتم.",
        ],
        "English": [
            "You're welcome! 😊 Let me know if you have any other questions.",
            "My pleasure! 🌟 Feel free to ask anytime.",
            "Happy to help! 😊 Anything else I can do for you?",
            "Anytime! 😊 Glad I could help.",
        ],
    },
    "goodbye": {
        "Persian": [
            "خداحافظ! روز خوبی داشته باشی 👋",
            "خداحافظ! 😊 هر وقت سوالی داشتی، برگرد.",
            "خدافظ! موفق باشی 🌟",
            "خداحافظ! امیدوارم دوباره ببینمت 👋",
        ],
        "English": [
            "Goodbye! Have a great day 👋",
            "Bye! 😊 Come back anytime you have questions.",
            "Take care! 🌟",
            "See you! 👋 Have a wonderful day.",
        ],
    },
    "farewell": {
        "Persian": [
            "شب بخیر! 🌙 خواب خوبی داشته باشی.",
            "روز خوبی داشته باشی! 😊",
            "شب بخیر! فردا هم در خدمتم.",
            "روز خوبی داشته باشی! 🌟",
        ],
        "English": [
            "Good night! 🌙 Sleep well.",
            "Have a great day! 😊",
            "Good night! See you tomorrow.",
            "Have a nice day! 🌟",
        ],
    },
}


import random as _random


def social_response(kind: SocialKind, language: str) -> str:
    """Return a curated social response (randomly rotated for variety)."""
    lang = language if language in ("Persian", "English") else "Persian"
    options = _RESPONSES[kind].get(lang) or _RESPONSES[kind]["Persian"]
    return _random.choice(options)


# ─────────────────────────────────────────────────────────
# Off-topic leak detection (for non-social answers)
# ─────────────────────────────────────────────────────────

_OFF_TOPIC_LEAKS = [
    r"درجه سانتی",
    r"آفتابی",
    r"بارانی",
    r"برفی",
    r"هوای تهران",
    r"قیمت بیت[\u200c]?کوین",
    r"قیمت دلار",
    r"بارسلونا",
    r"رئال مادرید",
    r"لیورپول",
    r"\d+-\d+.*(?:فوتبال|بازی)",
]


def postprocess(
    *,
    answer: str,
    user_message: str,
    language: str,
) -> str:
    """Clean up the LLM answer for non-social messages."""
    if not answer or not answer.strip():
        return answer

    result = answer.strip()

    # Detect off-topic leaks
    for pattern in _OFF_TOPIC_LEAKS:
        if re.search(pattern, result, re.IGNORECASE):
            log.warning("off_topic_leak", extra={"pattern": pattern})
            if language == "Persian":
                return "متأسفانه اطلاعاتی درباره این موضوع ندارم. من فقط می‌توانم درباره آکادمی دکتر اینگیلیش و دوره‌هایش کمکتون کنم."
            return "I'm sorry, I don't have information about that. I can only help with questions about Dr English Academy."

    return result
