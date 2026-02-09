import json
from sentence_transformers import SentenceTransformer
import numpy as np
import os

def main():
    # تنظیمات
    FAQ_FILE = "faq_normalized.json"
    OUTPUT_DIR = "faq_system"
    
    # ایجاد پوشه خروجی
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. بارگذاری FAQ
    print("📥 Loading FAQs...")
    with open(FAQ_FILE, "r", encoding="utf-8") as f:
        faqs = json.load(f)
    
    print(f"✅ Loaded {len(faqs)} FAQs")
    
    # 2. آماده‌سازی متون (سوال + پاسخ)
    print("📝 Preparing Q+A texts...")
    qa_texts = []
    for faq in faqs:
        text = f"سوال: {faq['question']}\nپاسخ: {faq['answer']}"
        qa_texts.append(text)
    
    # 3. بارگذاری مدل
    print("🤖 Loading model...")
    model = SentenceTransformer(
        "Qwen/Qwen3-Embedding-0.6B",
        device="cpu",
        trust_remote_code=True
    )
    
    # 4. تولید امبدینگ‌ها
    print("🔧 Generating embeddings...")
    embeddings = model.encode(
        qa_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    
    # 5. ذخیره
    print("💾 Saving files...")
    
    # امبدینگ‌ها
    np.save(os.path.join(OUTPUT_DIR, "embeddings.npy"), embeddings)
    
    # FAQ ها
    with open(os.path.join(OUTPUT_DIR, "faqs.json"), "w", encoding="utf-8") as f:
        json.dump(faqs, f, ensure_ascii=False, indent=2)
    
    # اطلاعات
    info = {
        "total_faqs": len(faqs),
        "embedding_dimension": embeddings.shape[1],
        "text_format": "سوال + پاسخ"
    }
    
    with open(os.path.join(OUTPUT_DIR, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    
    print(f"\n🎉 Done! Files saved in '{OUTPUT_DIR}/'")
    print(f"📊 Embeddings shape: {embeddings.shape}")
    print(f"📁 Files created:")
    print(f"   - embeddings.npy")
    print(f"   - faqs.json")
    print(f"   - info.json")

if __name__ == "__main__":
    main()