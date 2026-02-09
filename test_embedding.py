# test_embedding_fixed_for_your_files.py
import numpy as np
import json
from sentence_transformers import SentenceTransformer
import torch
import os

print("🔍 Detected your file structure...")
print("=" * 60)

# مسیرها
current_dir = os.getcwd()
embeddings_dir = os.path.join(current_dir, "embeddings")

# فایل‌های موجود
files = os.listdir(embeddings_dir)
print("📋 Available embedding files:")
for file in sorted(files):
    if file.endswith(".npy"):
        full_path = os.path.join(embeddings_dir, file)
        size_kb = os.path.getsize(full_path) / 1024
        print(f"   📁 {file} ({size_kb:.1f} KB)")

print("\n📋 Available metadata files:")
for file in sorted(files):
    if file.endswith(".json") and "metadata" in file:
        print(f"   📄 {file}")

# ===== بارگذاری داده‌ها =====
print("\n" + "=" * 60)
print("📥 Loading data...")

# بارگذاری امبدینگ‌ها - با نام‌های واقعی فایل‌های شما
q_embeddings = np.load(os.path.join(embeddings_dir, "question_only_embeddings.npy"))
qa_embeddings = np.load(os.path.join(embeddings_dir, "question_answer_combined_embeddings.npy"))
a_embeddings = np.load(os.path.join(embeddings_dir, "answer_only_embeddings.npy"))

# بارگذاری متادیتا (همه یکسان هستند، یکی را انتخاب کن)
metadata_file = os.path.join(embeddings_dir, "question_only_metadata.json")
with open(metadata_file, "r", encoding="utf-8") as f:
    faqs = json.load(f)

print(f"✅ Loaded {len(faqs)} FAQs")
print(f"📊 Embedding shapes:")
print(f"   - Question only: {q_embeddings.shape}")
print(f"   - Q+A combined: {qa_embeddings.shape}")
print(f"   - Answer only: {a_embeddings.shape}")

# بارگذاری خلاصه
summary_file = os.path.join(embeddings_dir, "embedding_summary.json")
if os.path.exists(summary_file):
    with open(summary_file, "r", encoding="utf-8") as f:
        summary = json.load(f)
    print(f"\n🤖 Model used: {summary.get('model_used', 'Unknown')}")
    print(f"📱 Device: {summary.get('device', 'Unknown')}")

# ===== بارگذاری مدل =====
print("\n🚀 Loading model for query encoding...")
try:
    # مدلی که برای ساخت امبدینگ استفاده کردید
    model_name = summary.get('model_used', 'Qwen/Qwen3-Embedding-0.6B') if 'summary' in locals() else 'Qwen/Qwen3-Embedding-0.6B'
    print(f"   Using: {model_name}")
    
    model = SentenceTransformer(model_name, device="cpu", trust_remote_code=True)
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"⚠️ Could not load model: {e}")
    print("🔧 Trying alternative model...")
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
    print("✅ Alternative model loaded")

# ===== تابع جستجو =====
def search_similar_questions(query, embeddings, faqs, top_k=5):
    """جستجوی سوالات مشابه"""
    # امبدینگ سوال جدید
    query_embedding = model.encode(
        [query], 
        convert_to_numpy=True, 
        normalize_embeddings=True,
        show_progress_bar=False
    )[0]
    
    # محاسبه similarity (cosine similarity)
    similarities = np.dot(embeddings, query_embedding)
    
    # پیدا کردن بهترین matches
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append({
            "rank": len(results) + 1,
            "score": float(similarities[idx]),
            "question": faqs[idx].get("question", "No question"),
            "answer": faqs[idx].get("answer", "No answer")[:100] + "..."
        })
    
    return results

# ===== تست =====
print("\n" + "=" * 60)
print("🧪 STARTING TESTS")
print("=" * 60)

# سوالات تست
test_queries = [
    "چگونه انگلیسی یاد بگیرم؟",
    "هزینه کلاس‌ها چقدر است؟",
    "آیا مدرک معتبر می‌دهید؟",
    "کلاس آنلاین دارید؟",
    "نشانی وبسایت رو میشه بگید؟",
    "برای کودکان هم کلاس دارید؟",
    "آزمون تعیین سطح چجوریه؟"
]

# برای ذخیره نتایج مقایسه
all_results = []

for i, query in enumerate(test_queries, 1):
    print(f"\n🔍 Test {i}: '{query}'")
    print("-" * 60)
    
    # جستجو با انواع مختلف
    results_q = search_similar_questions(query, q_embeddings, faqs, top_k=3)
    results_qa = search_similar_questions(query, qa_embeddings, faqs, top_k=3)
    results_a = search_similar_questions(query, a_embeddings, faqs, top_k=3)
    
    # نمایش نتایج
    print("📌 با امبدینگ **سوالات تنها**:")
    for r in results_q:
        print(f"   #{r['rank']} | Score: {r['score']:.4f}")
        print(f"      Q: {r['question']}")
    
    print("\n📌 با امبدینگ **سوال+پاسخ**:")
    for r in results_qa:
        print(f"   #{r['rank']} | Score: {r['score']:.4f}")
        print(f"      Q: {r['question']}")
    
    print("\n📌 با امبدینگ **پاسخ‌ها تنها**:")
    for r in results_a:
        print(f"   #{r['rank']} | Score: {r['score']:.4f}")
        print(f"      Q: {r['question']}")
    
    # ذخیره برای مقایسه
    all_results.append({
        "query": query,
        "question_only": results_q[0]["score"] if results_q else 0,
        "q_a_combined": results_qa[0]["score"] if results_qa else 0,
        "answer_only": results_a[0]["score"] if results_a else 0
    })
    
    print("-" * 60)

# ===== تحلیل نتایج =====
print("\n" + "=" * 60)
print("📊 ANALYSIS AND COMPARISON")
print("=" * 60)

# محاسبه میانگین score برای هر استراتژی
avg_q = np.mean([r["question_only"] for r in all_results])
avg_qa = np.mean([r["q_a_combined"] for r in all_results])
avg_a = np.mean([r["answer_only"] for r in all_results])

print(f"\n📈 Average similarity scores across all test queries:")
print(f"   • Questions only: {avg_q:.4f}")
print(f"   • Q+A combined:   {avg_qa:.4f}")
print(f"   • Answers only:   {avg_a:.4f}")

print(f"\n🏆 Best strategy per query:")
for i, r in enumerate(all_results, 1):
    best = max(r["question_only"], r["q_a_combined"], r["answer_only"])
    best_name = ""
    if best == r["question_only"]:
        best_name = "Questions only"
    elif best == r["q_a_combined"]:
        best_name = "Q+A combined"
    else:
        best_name = "Answers only"
    
    print(f"   Query {i}: {best_name} (score: {best:.4f})")

# شمارش برنده‌ها
wins = {"Questions only": 0, "Q+A combined": 0, "Answers only": 0}
for r in all_results:
    best = max(r["question_only"], r["q_a_combined"], r["answer_only"])
    if best == r["question_only"]:
        wins["Questions only"] += 1
    elif best == r["q_a_combined"]:
        wins["Q+A combined"] += 1
    else:
        wins["Answers only"] += 1

print(f"\n🎯 Overall winner: {max(wins, key=wins.get)}")
print(f"   Wins count: {wins}")

print(f"\n💡 Recommendation:")
if wins["Q+A combined"] >= wins["Questions only"]:
    print("   'Q+A combined' is recommended (more contextual information)")
else:
    print("   'Questions only' is recommended (more focused on queries)")

# ===== تست همه انواع امبدینگ‌ها =====
print("\n" + "=" * 60)
print("🧪 TESTING ALL EMBEDDING VARIATIONS")
print("=" * 60)

# بارگذاری همه انواع
embedding_files = {
    "question_only": "question_only_embeddings.npy",
    "question_answer_combined": "question_answer_combined_embeddings.npy",
    "question_colon_answer": "question_colon_answer_embeddings.npy",
    "qa_template": "qa_template_embeddings.npy",
    "answer_only": "answer_only_embeddings.npy"
}

# تست یک سوال نمونه
sample_query = "چگونه انگلیسی یاد بگیرم؟"
print(f"\n🔍 Sample query: '{sample_query}'")
print("-" * 50)

for name, filename in embedding_files.items():
    if filename in files:
        try:
            embeddings = np.load(os.path.join(embeddings_dir, filename))
            results = search_similar_questions(sample_query, embeddings, faqs, top_k=1)
            if results:
                print(f"📌 {name}:")
                print(f"   Score: {results[0]['score']:.4f}")
                print(f"   Match: {results[0]['question'][:50]}...")
        except Exception as e:
            print(f"❌ Error loading {name}: {e}")