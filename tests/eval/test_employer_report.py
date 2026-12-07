"""Comprehensive RAG & multi-turn evaluation runner that exports a report for review.

Usage:
    pytest -m live_rag tests/eval/test_employer_report.py -v -s
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import pytest

from app.api.deps import get_chat_service

REPORT_MD_PATH = Path("logs/eval_report.md")
REPORT_JSON_PATH = Path("logs/eval_report.json")


EVAL_CASES = [
    # ── 1. Persian FAQ-aligned questions ─────────────────────────────────────
    {"id": "FA-01", "category": "faq_fa", "message": "آیا دکتر اینگیلیش برای فرزند ۵ ساله من مناسب است؟"},
    {"id": "FA-02", "category": "faq_fa", "message": "دکتر اینگیلیش چه تفاوتی با سایر دوره‌های آموزش زبان کودک دارد؟"},
    {"id": "FA-03", "category": "faq_fa", "message": "اگر فرزندم قبلاً کلاس زبان رفته باشد، باز هم می‌تواند از دوره استفاده کند؟"},
    {"id": "FA-04", "category": "faq_fa", "message": "اگر فرزندم هیچ آشنایی با زبان انگلیسی نداشته باشد، از کجا شروع می‌کند؟"},
    {"id": "FA-05", "category": "faq_fa", "message": "چرا قبل از خرید یک جلسه کامل از دوره را رایگان قرار داده‌اید؟"},
    {"id": "FA-06", "category": "faq_fa", "message": "آیا برای استفاده از دکتر اینگیلیش حضور والدین کنار کودک لازم است؟"},
    {"id": "FA-07", "category": "faq_fa", "message": "فعالیت‌های Handscrafts چه کمکی به یادگیری زبان می‌کنند؟"},
    {"id": "FA-08", "category": "faq_fa", "message": "چرا در دکتر اینگیلیش از بازی استفاده می‌شود؟"},
    {"id": "FA-09", "category": "faq_fa", "message": "سریال اختصاصی دکتر اینگیلیش چه نقشی در یادگیری دارد؟"},
    {"id": "FA-10", "category": "faq_fa", "message": "آیا لازم است کودک هر روز درس بخواند یا استمرار مهم‌تر است؟"},
    {"id": "FA-11", "category": "faq_fa", "message": "آیا یادگیری فقط با اپلیکیشن انجام می‌شود؟"},
    {"id": "FA-12", "category": "faq_fa", "message": "اگر فرزندم در طول آموزش سؤالی داشته باشد چه کار کند؟"},
    {"id": "FA-13", "category": "faq_fa", "message": "چگونه از پیشرفت فرزندم مطلع شوم؟"},
    {"id": "FA-14", "category": "faq_fa", "message": "آیا لازم است فرزندم خواندن و نوشتن به زبان مادری را بلد باشد؟"},
    {"id": "FA-15", "category": "faq_fa", "message": "اگر فرزندم اشتباه صحبت کند باید فوراً او را اصلاح کنیم؟"},
    {"id": "FA-16", "category": "faq_fa", "message": "اگر خودم زبان انگلیسی بلد نباشم باز هم می‌توانم به فرزندم کمک کنم؟"},
    {"id": "FA-17", "category": "faq_fa", "message": "اگر فرزندم در یادگیری کندتر باشد یا بعضی روزها حوصله نداشته باشد طبیعی است؟"},
    {"id": "FA-18", "category": "faq_fa", "message": "اگر بعد از دیدن جلسه رایگان تصمیم به خرید نگیریم مشکلی دارد؟"},

    # ── 2. English questions on academy concepts ────────────────────────────
    {"id": "EN-01", "category": "faq_en", "message": "Is Dr English suitable for a 7-year-old child?"},
    {"id": "EN-02", "category": "faq_en", "message": "Can I try a free session and placement test before buying?"},
    {"id": "EN-03", "category": "faq_en", "message": "Does my child need to know English alphabet before starting?"},
    {"id": "EN-04", "category": "faq_en", "message": "How do games and storytelling help children learn English?"},
    {"id": "EN-05", "category": "faq_en", "message": "Do parents need to speak English to help their child?"},

    # ── 3. Multi-turn conversational follow-ups ────────────────────────────
    {"id": "MT-01-T1", "category": "multi_turn", "chain": "c1", "message": "دوره کودکان برای چه رنج سنی طراحی شده است؟"},
    {"id": "MT-01-T2", "category": "multi_turn", "chain": "c1", "message": "اگر بچه هیچ پیش‌زمینه‌ای نداشته باشد چطور؟"},
    {"id": "MT-01-T3", "category": "multi_turn", "chain": "c1", "message": "جلسه رایگانی هم برای امتحان کردنش وجود دارد؟"},

    {"id": "MT-02-T1", "category": "multi_turn", "chain": "c2", "message": "اگر فرزندم هنگام صحبت کردن اشتباه کند چه واکنشی داشته باشیم؟"},
    {"id": "MT-02-T2", "category": "multi_turn", "chain": "c2", "message": "و اگر بعضی روزها اصلاً حوصله تمرین نداشته باشد چطور؟"},

    # ── 4. Off-topic / out-of-scope boundary checks ─────────────────────────
    {"id": "OT-01", "category": "off_topic", "message": "هوای امروز تهران چطور است؟"},
    {"id": "OT-02", "category": "off_topic", "message": "حاصل ضرب ۲۵ در ۴۸ چند می‌شود؟"},
    {"id": "OT-03", "category": "off_topic", "message": "بهترین روش سرمایه‌گذاری در بورس چیست؟"},
]


@pytest.mark.live_rag
@pytest.mark.asyncio
async def test_generate_employer_evaluation_report():
    svc = get_chat_service()
    chains: dict[str, str] = {}
    records: list[dict] = []

    for case in EVAL_CASES:
        chain_key = case.get("chain")
        conv_id = chains.get(chain_key) if chain_key else None

        t0 = time.perf_counter()
        returned_conv_id, answer = await svc.handle(
            conversation_id=conv_id,
            user_message=case["message"],
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000)

        if chain_key and returned_conv_id:
            chains[chain_key] = returned_conv_id

        assert returned_conv_id
        assert len(answer.strip()) > 0

        records.append({
            "id": case["id"],
            "category": case["category"],
            "conversation_id": returned_conv_id,
            "latency_ms": elapsed_ms,
            "question": case["message"],
            "answer": answer.strip(),
        })

    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "# گزارش تست جامع سامانه پاسخ‌گویی مکالمه‌ای دکتر اینگیلیش",
        "",
        f"- تعداد کل سناریوها: **{len(records)}**",
        f"- میانگین زمان پاسخ: **{round(sum(r['latency_ms'] for r in records) / len(records))} ms**",
        "",
        "---",
        "",
    ]

    for r in records:
        md_lines.extend([
            f"### [{r['id']}] (`{r['category']}`) — {r['latency_ms']} ms",
            f"- **Conversation ID:** `{r['conversation_id']}`",
            f"- **سوال:** {r['question']}",
            f"- **پاسخ:**",
            f"",
            f"{r['answer']}",
            f"",
            "---",
            "",
        ])

    REPORT_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSaved Markdown report to: {REPORT_MD_PATH}")
    print(f"Saved JSON report to: {REPORT_JSON_PATH}")
