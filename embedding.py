# embedding.py
import json
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient, models

from text_utils import normalize_query

COLLECTION_NAME = "faq_collection_v2_hybrid"


def main():
    client = QdrantClient(url="http://localhost:6333")

    with open("data/faq_normalized_v1.json", "r", encoding="utf-8") as f:
        faqs = json.load(f)

    model = BGEM3FlagModel("./bge-m3", use_fp16=False)

    # امبدینگ فقط روی سؤال، با همان نرمال‌سازی‌ای که روی سؤال کاربر اعمال می‌شود
    questions = [normalize_query(f["question"]) for f in faqs]
    out = model.encode(
        questions,
        batch_size=16,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )

    points = []
    for idx, faq in enumerate(faqs):
        sparse_raw = out["lexical_weights"][idx]
        points.append(
            models.PointStruct(
                id=idx,
                vector={
                    "dense": out["dense_vecs"][idx].tolist(),
                    "sparse": models.SparseVector(
                        indices=[int(k) for k in sparse_raw.keys()],
                        values=[float(v) for v in sparse_raw.values()],
                    ),
                },
                payload={
                    "faq_id": faq["id"],
                    "question": faq["question"],
                    "answer": faq["answer"],
                },
            )
        )

    client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)

    count = client.count(collection_name=COLLECTION_NAME, exact=True).count
    print(f"✅ {count} سوال متداول به «{COLLECTION_NAME}» اضافه شد (انتظار: {len(faqs)}).")


if __name__ == "__main__":
    main()
