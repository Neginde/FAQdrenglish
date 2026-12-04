"""Qdrant hybrid retrieval — async (AsyncQdrantClient).

Pipeline:
  1. Hybrid search: prefetch dense + sparse → RRF fusion (top 2*limit candidates)
  2. Separate dense-only query to get actual cosine scores
  3. Filter candidates:
       - dense_score >= dense_threshold
       - dense_score >= (top_score - relative_gap)
  4. Return up to `limit` FAQItems

Why two queries?  RRF fusion returns a *rank*, not a comparable score.
We need dense cosine scores to apply thresholds, so we re-query dense-only.
"""

from __future__ import annotations

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from app.rag.faq_item import FAQItem


class QdrantStore:
    def __init__(
        self,
        url: str,
        collection_name: str,
        dense_threshold: float = 0.55,
        relative_gap: float = 0.10,
    ) -> None:
        self._client = AsyncQdrantClient(url=url)
        self._collection = collection_name
        self._dense_threshold = dense_threshold
        self._relative_gap = relative_gap

    @property
    def client(self) -> AsyncQdrantClient:
        """Expose the raw client (used by /health)."""
        return self._client

    @property
    def collection_name(self) -> str:
        return self._collection

    async def collection_exists(self) -> bool:
        try:
            return await self._client.collection_exists(self._collection)
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.close()

    async def search(
        self,
        dense: list[float],
        sparse: dict[str, float],
        limit: int = 3,
        *,
        dense_threshold: float | None = None,
        relative_gap: float | None = None,
    ) -> list[FAQItem]:
        """Hybrid search with threshold + relative-gap filtering.

        Args:
            dense: 1024-dim dense vector (from BGE-M3)
            sparse: {token_id_as_str: weight} from BGE-M3 lexical weights
            limit: max number of items to return

        Returns:
            FAQItem list, ordered by dense cosine score (descending).
        """
        dense_threshold = (
            self._dense_threshold if dense_threshold is None else dense_threshold
        )
        relative_gap = (
            self._relative_gap if relative_gap is None else relative_gap
        )

        sparse_vec = qm.SparseVector(
            indices=[int(k) for k in sparse.keys()],
            values=[float(v) for v in sparse.values()],
        )

        try:
            # 1) Hybrid prefetch + RRF fusion
            hybrid_response = await self._client.query_points(
                collection_name=self._collection,
                prefetch=[
                    qm.Prefetch(query=dense, using="dense", limit=limit * 2),
                    qm.Prefetch(query=sparse_vec, using="sparse", limit=limit * 2),
                ],
                query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                limit=limit * 2,
                with_payload=True,
            )
            hybrid_results = hybrid_response.points

            # 2) Dense-only scores (for threshold filtering)
            dense_response = await self._client.query_points(
                collection_name=self._collection,
                query=dense,
                using="dense",
                limit=limit * 4,
            )
            dense_results = dense_response.points
            dense_score_map = {r.id: r.score for r in dense_results}
            top_score = max(dense_score_map.values(), default=0.0)

            # 3) Filter
            out: list[FAQItem] = []
            for r in hybrid_results:
                score = dense_score_map.get(r.id, 0.0)
                if score < dense_threshold:
                    continue
                if score < top_score - relative_gap:
                    continue
                payload = r.payload or {}
                out.append(
                    FAQItem(
                        id=str(payload.get("faq_id", r.id)),
                        question=payload.get("question", ""),
                        answer=payload.get("answer", ""),
                        score=float(score),
                    )
                )
                if len(out) >= limit:
                    break
            return out
        except Exception:
            # Qdrant down or collection missing → degrade gracefully
            return []
