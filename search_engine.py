# simple_faq_search.py
import numpy as np
import faiss
import json
import os
from sentence_transformers import SentenceTransformer

class SimpleFAQSearch:
    
    def __init__(self, index_dir="faiss_index"):
        """
        مقداردهی اولیه سیستم
        
        Args:
            index_dir: پوشه حاوی فایل‌های FAISS
        """
        # بارگذاری index
        self.index = faiss.read_index(os.path.join(index_dir, "faq_index.bin"))
        
        # بارگذاری FAQ ها
        with open(os.path.join(index_dir, "faq_metadata.json"), "r", encoding="utf-8") as f:
            self.faqs = json.load(f)
        
        # بارگذاری مدل
        self.model = SentenceTransformer(
            "Qwen/Qwen3-Embedding-0.6B",
            device="cpu",
            trust_remote_code=True
        )
        
        print(f"✅ سیستم آماده! {len(self.faqs)} FAQ بارگذاری شد")
    
    def ask(self, question, threshold=0.3):
        """
        پرسیدن سوال و دریافت بهترین پاسخ
        
        Args:
            question: سوال کاربر
            threshold: حداقل similarity برای برگرداندن پاسخ (0.0 تا 1.0)
            
        Returns:
            پاسخ یا پیام عدم یافت
        """
        # ایجاد embedding برای سوال
        query_embedding = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0].reshape(1, -1)
        
        # جستجو در index (فقط 1 نتیجه)
        distances, indices = self.index.search(query_embedding, 1)
        score = distances[0][0]
        idx = indices[0][0]
        
        # بررسی threshold
        if score >= threshold:
            return {
                "found": True,
                "answer": self.faqs[idx]["answer"],
                "matched_question": self.faqs[idx]["question"],
                "similarity": float(score)
            }
        else:
            return {
                "found": False,
                "message": "پاسخی برای سوال شما پیدا نشد.",
                "similarity": float(score)
            }

# تست ساده سیستم
def main():
    # ایجاد سیستم
    print("🔧 در حال راه‌اندازی سیستم جستجو...")
    faq_system = SimpleFAQSearch()
    
    print("\n" + "=" * 50)
    print("🔍 سیستم جستجوی FAQ")
    print("=" * 50)
    
    # جستجوی تعاملی
    while True:
        print("\n" + "-" * 50)
        user_question = input("❓ سوال خود را بپرسید (یا 'exit' برای خروج): ").strip()
        
        if user_question.lower() in ['exit', 'خروج', 'quit']:
            print("👋 خداحافظ!")
            break
        
        if not user_question:
            print("⚠️ لطفاً یک سوال وارد کنید.")
            continue
        
        # جستجو
        result = faq_system.ask(user_question, threshold=0.3)
        
        # نمایش نتیجه
        if result["found"]:
            print(f"\n✅ پاسخ: {result['answer']}")
            print(f"📊 شباهت: {result['similarity']:.2%}")
        else:
            print(f"\n❌ {result['message']}")
            print(f"📊 شباهت: {result['similarity']:.2%}")

if __name__ == "__main__":
    main()