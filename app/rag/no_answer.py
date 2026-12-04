"""Bilingual fallback message when retrieval returns nothing.

Extracted from search_engine.py SimpleFAQSearch._build_no_answer_message.
"""

from __future__ import annotations

from app.core.config import get_settings


def build_no_answer_message(language: str | None) -> str:
    """Bilingual (Persian/English) fallback.

    Args:
        language: "Persian" | "English" | None (None → bilingual)
    """
    s = get_settings()
    wa_en = s.support_whatsapp
    wa_fa = s.support_whatsapp_fa

    if language == "English":
        return (
            "I'm sorry, I couldn't find a precise answer to this right now. 🌱\n\n"
            "Don't worry, our support team is happy to help! "
            f"You (or your parents) can message us on WhatsApp at «{wa_en}». "
            "Please describe your question clearly at the start of your message. 💬"
        )
    if language == "Persian":
        return (
            "متأسفانه در حال حاضر نتوانستم جواب دقیقی برای این سؤال پیدا کنم. 🌱\n\n"
            "اما نگران نباش! تیم پشتیبانی ما با کمال میل کمکت می‌کند. "
            f"می‌توانی همراه پدر یا مادرت از طریق واتساپ به شمارهٔ «{wa_fa}» پیام بدهی. "
            "لطفاً سؤالت را همان ابتدای پیام واضح بنویس تا سریع‌تر و بهتر کمکت کنیم. 💬"
        )
    # language is None → bilingual
    return (
        "متأسفانه در حال حاضر نتوانستم جواب دقیقی برای این سؤال پیدا کنم. 🌱\n"
        "اما نگران نباش! تیم پشتیبانی ما کمکت می‌کند. / "
        "I couldn't find a precise answer right now, but our support team is happy to help!\n"
        f"WhatsApp: «{wa_fa}» / «{wa_en}»\n"
        "لطفاً سؤالت را واضح بنویس. / Please describe your question clearly. 💬"
    )
