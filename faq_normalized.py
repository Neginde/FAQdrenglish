import json
from text_utils import normalize_text

with open("data/faq_data_v1.json", "r", encoding="utf-8") as f:
    faqs = json.load(f)

for item in faqs:
    item["question"] = normalize_text(item["question"])
    item["answer"] = normalize_text(item["answer"])

with open("data/faq_normalized_v1.json", "w", encoding="utf-8") as f:
    json.dump(faqs, f, ensure_ascii=False, indent=2)

print(f"✅ Normalized {len(faqs)} FAQs.")
