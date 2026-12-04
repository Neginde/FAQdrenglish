import json
import os
import re
from typing import Dict, List

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

# کاراکترهای نامرئی جهت‌نما که در Word راست‌به‌چپ زیاد پیدا می‌شوند
INVISIBLE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")

# سوال: "Q:" یا "Q:متن" یا ":Q"
Q_RE = re.compile(r"^\s*(?::\s*Q(?![A-Za-z])\s*:?|Q\s*[:：])\s*", re.I)
# جواب: "A:" یا "A:متن" یا ":A متن" یا خطی که فقط "A" است
# (App, Android, Always و ... تطبیق نمی‌خورند)
A_RE = re.compile(r"^\s*(?::\s*A(?![A-Za-z])\s*:?|A\s*[:：]|A\s*$)\s*", re.I)


def _split(text: str):
    for line in text.split("\n"):
        line = INVISIBLE.sub("", line).strip()
        if line:
            yield line


def iter_lines(doc):
    """پاراگراف‌ها و جدول‌ها را به ترتیب واقعی سند می‌خواند."""
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            yield from _split(Paragraph(child, doc).text)
        elif child.tag.endswith("}tbl"):
            table = Table(child, doc)
            for row in table.rows:
                seen = set()
                for cell in row.cells:
                    if cell._tc in seen:  # سلول ادغام‌شده
                        continue
                    seen.add(cell._tc)
                    for p in cell.paragraphs:
                        yield from _split(p.text)


def parse_lines(lines) -> List[Dict]:
    """منطق اصلی پارس. مستقل از فایل Word، پس به‌راحتی قابل تست است."""
    faqs, cur, mode = [], None, None

    for line in lines:
        line = INVISIBLE.sub("", line).strip()
        if not line:
            continue

        if Q_RE.match(line):
            if cur:
                faqs.append(cur)
            cur = {"question": Q_RE.sub("", line, count=1).strip(), "answer": ""}
            mode = "q"

        elif cur is not None and A_RE.match(line):
            mode = "a"
            rest = A_RE.sub("", line, count=1).strip()
            if rest:
                cur["answer"] += ("\n\n" if cur["answer"] else "") + rest

        elif cur is not None:
            if mode == "q":                      # سوال چندخطی
                cur["question"] += " " + line
            else:                                # ادامهٔ جواب
                cur["answer"] += ("\n\n" if cur["answer"] else "") + line

    if cur:
        faqs.append(cur)

    for f in faqs:
        f["question"] = f["question"].strip()
        f["answer"] = f["answer"].strip()
    return faqs


class FAQExtractor:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.faqs: List[Dict] = []

    def extract(self) -> List[Dict]:
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"{self.filepath} not found")

        doc = Document(self.filepath)
        faqs = parse_lines(iter_lines(doc))

        self.faqs = self._dedup(faqs)
        for i, f in enumerate(self.faqs, 1):
            f["id"] = f"FAQ_{i:03d}"
        self._report()
        return self.faqs

    def _dedup(self, faqs):
        """بر اساس سوال: طولانی‌ترین جواب را نگه دار."""
        best, order = {}, []
        for f in faqs:
            key = f["question"]
            if key not in best:
                best[key] = f
                order.append(key)
            elif len(f["answer"]) > len(best[key]["answer"]):
                print(f"  ♻️ جایگزین شد (طولانی‌تر): {key[:50]}")
                best[key] = f
            else:
                print(f"  🗑️ تکراری حذف شد: {key[:50]}")
        return [best[k] for k in order]

    def _report(self):
        empty_a = [f["question"][:50] for f in self.faqs if not f["answer"]]
        empty_q = [f["answer"][:50] for f in self.faqs if not f["question"]]
        print(f"\n📊 تعداد FAQ: {len(self.faqs)}")
        if empty_a:
            print(f"⚠️ {len(empty_a)} سوال بدون جواب:")
            for q in empty_a:
                print("   -", q)
        if empty_q:
            print(f"⚠️ {len(empty_q)} جواب بدون سوال:")
            for a in empty_q:
                print("   -", a)

    def save_to_json(self, output_path="faq_data.json"):
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.faqs, f, ensure_ascii=False, indent=2)
        print(f"✅ {len(self.faqs)} FAQs saved to {output_path}")


if __name__ == "__main__":
    extractor = FAQExtractor("data/DrEnglish_FAQ_V1.docx")
    extractor.extract()
    extractor.save_to_json("data/faq_data_v1.json")
