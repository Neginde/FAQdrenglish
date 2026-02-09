from docx import Document
import json
import re
import os
from typing import Dict, List

class FAQExtractor:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.faqs: List[Dict] = []
        
    def clean_question(self, text: str) -> str:
        """پاکسازی متن سوال"""
        patterns = [
            r"^\d+[-–.)]\s*",
            r"^Q\d+[:.]?\s*",
            r"^سوال\s*\d+[:.]?\s*",
            r"^Question\s*\d+[:.]?\s*"
        ]
        for pattern in patterns:
            text = re.sub(pattern, "", text)
        return text.strip()
    
    def clean_answer(self, text: str) -> str:
        """پاکسازی متن پاسخ"""
        text = re.sub(r"^پاسخ\s*[:：]?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^Answer\s*[:：]?\s*", "", text, flags=re.IGNORECASE)
        return text.strip()
    
    def extract(self) -> List[Dict]:
        """استخراج FAQ از فایل Word"""
        try:
            if not os.path.exists(self.filepath):
                raise FileNotFoundError(f"File {self.filepath} not found")
            
            doc = Document(self.filepath)
            current = None
            
            for para in doc.paragraphs:
                text = para.text.strip()
                if not text:
                    continue
                
                # تشخیص سوال - Heading 2 یا الگوهای خاص
                style = para.style.name.lower() if para.style and para.style.name else ""
                is_question = ("heading" in style and "2" in style) or \
                             re.match(r"^(Q\d+|سوال|Question|q\d+)", text, re.IGNORECASE)
                
                if is_question:
                    if current:
                        current["answer"] = current["answer"].strip()
                        self.faqs.append(current)
                    
                    clean_q = self.clean_question(text)
                    current = {
                        "id": f"FAQ_{len(self.faqs) + 1:03d}",
                        "question": clean_q,
                        "answer": "",
                        "category": "general"  # می‌توانید بعداً کتگوری اضافه کنید
                    }
                elif current:
                    # اضافه کردن به پاسخ
                    clean_a = self.clean_answer(text)
                    if clean_a:
                        if current["answer"]:
                            current["answer"] += "\n\n"
                        current["answer"] += clean_a
            
            # اضافه کردن آخرین FAQ
            if current:
                current["answer"] = current["answer"].strip()
                self.faqs.append(current)
            
            return self.faqs
            
        except Exception as e:
            print(f"Error during extraction: {e}")
            return []
    
    def save_to_json(self, output_path: str = "faq.json"):
        """ذخیره نتایج در فایل JSON"""
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(self.faqs, f, ensure_ascii=False, indent=2)
            print(f"✅ {len(self.faqs)} questions saved to {output_path}")
            return True
        except Exception as e:
            print(f"Error saving to JSON: {e}")
            return False

# استفاده
if __name__ == "__main__":
    extractor = FAQExtractor("DrEnglish FAQ.docx")
    faqs = extractor.extract()
    if faqs:
        extractor.save_to_json("faq_data.json")
