import json
import re

def normalize_text(text):
    text = text.strip()
    text = re.sub(r"\s+", " ", text)      # حذف فاصله‌های اضافی
    text = re.sub(r"\s+([؟!?،.])", r"\1", text)  # حذف فاصله قبل از علائم
    return text

with open("faq_data.json", "r", encoding="utf-8") as f:
    faqs = json.load(f)

for item in faqs:
    item["question"] = normalize_text(item["question"])
    item["answer"] = normalize_text(item["answer"])

with open("faq_normalized.json", "w", encoding="utf-8") as f:
    json.dump(faqs, f, ensure_ascii=False, indent=2)

print("Normalized JSON saved.")
