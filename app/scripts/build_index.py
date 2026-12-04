"""Build Qdrant hybrid collection from FAQ JSON.

Usage:
    python -m app.scripts.build_index
    # or via Makefile: make build-index

Reads: settings.faq_data_path  (default: ./data/faq_normalized_v1.json)
Writes: collection at settings.qdrant_url / settings.collection_name

Creates collection with:
- named vector "dense": 1024-dim cosine (BGE-M3 dense)
- named sparse "sparse": IDF-modified (BGE-M3 lexical weights)

Encodes only the `question` field (not answer) — same normalization as
query time (normalize_query).
"""

from __future__ import annotations

import json
from pathlib import Path

from qdrant_client import QdrantClient, models

from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.rag.embedder import get_embedder
from app.text_utils import normalize_query

log = get_logger("build_index")


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)

    faq_path = Path(settings.faq_data_path)
    if not faq_path.exists():
        raise SystemExit(f"FAQ file not found: {faq_path}")

    with faq_path.open("r", encoding="utf-8") as f:
        faqs = json.load(f)
    log.info("faq_loaded", extra={"count": len(faqs), "path": str(faq_path)})

    client = QdrantClient(url=settings.qdrant_url)
    embedder = get_embedder()

    # Encode questions only
    questions = [normalize_query(f["question"]) for f in faqs]
    vectors = embedder.encode_batch(questions, batch_size=16)
    log.info("embeddings_done", extra={"count": len(questions)})

    if client.collection_exists(settings.collection_name):
        log.info("deleting_existing_collection")
        client.delete_collection(settings.collection_name)

    client.create_collection(
        collection_name=settings.collection_name,
        vectors_config={
            "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )

    points: list[models.PointStruct] = []
    for idx, faq in enumerate(faqs):
        sparse_raw = vectors["sparse"][idx]
        points.append(
            models.PointStruct(
                id=idx,
                vector={
                    "dense": vectors["dense"][idx],
                    "sparse": models.SparseVector(
                        indices=[int(k) for k in sparse_raw.keys()],
                        values=[float(v) for v in sparse_raw.values()],
                    ),
                },
                payload={
                    "faq_id": faq.get("id", str(idx)),
                    "question": faq["question"],
                    "answer": faq["answer"],
                },
            )
        )

    client.upsert(
        collection_name=settings.collection_name, points=points, wait=True
    )
    count = client.count(collection_name=settings.collection_name, exact=True).count
    log.info(
        "index_built",
        extra={"count": count, "expected": len(faqs), "collection": settings.collection_name},
    )
    print(f"✅ {count} FAQ items indexed into «{settings.collection_name}»")


if __name__ == "__main__":
    main()
