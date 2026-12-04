"""BGE-M3 embedder with thread-safe encode.

Extracted from search_engine.py:
- _make_bge_model(): handles FlagEmbedding 1.3.x (device=) vs 1.4.x (devices=[])
- _EMBED_LOCK: BGE model is not thread-safe; we serialize encode() calls

Lazy singleton via get_embedder() to avoid loading the model twice.
"""

from __future__ import annotations

import threading

from FlagEmbedding import BGEM3FlagModel

from app.core.config import get_settings

_EMBED_LOCK = threading.Lock()


def _make_bge_model(model_path: str, device: str) -> BGEM3FlagModel:
    """Build BGEM3FlagModel supporting both FlagEmbedding 1.3.x and 1.4.x."""
    use_fp16 = device == "cuda"
    try:
        # FlagEmbedding 1.4.x uses `devices=[...]`
        return BGEM3FlagModel(model_path, use_fp16=use_fp16, devices=[device])
    except TypeError:
        # FlagEmbedding 1.3.x uses `device=...`
        return BGEM3FlagModel(model_path, use_fp16=use_fp16, device=device)


class BGEEmbedder:
    """Wraps BGEM3FlagModel with a thread-safe encode method.

    Returns dense + sparse vectors, matching Qdrant's hybrid collection layout.
    """

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        self._model = _make_bge_model(model_path, device)

    def encode_query(self, text: str) -> dict:
        """Encode a single query, returning {'dense': [...], 'sparse': {id: weight}}.

        Serialized via _EMBED_LOCK — BGE model is not reentrant.
        """
        with _EMBED_LOCK:
            out = self._model.encode(
                text,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
        # out["dense_vecs"]: np.ndarray shape (1, 1024)
        # out["lexical_weights"]: list[dict[str, float]]  (length 1)
        return {
            "dense": out["dense_vecs"][0].tolist(),
            "sparse": out["lexical_weights"][0],
        }

    def encode_batch(self, texts: list[str], batch_size: int = 16) -> dict:
        """Encode many texts at once (used by build_index script).

        Returns:
            {'dense': list[list[float]], 'sparse': list[dict[str, float]]}
        """
        with _EMBED_LOCK:
            out = self._model.encode(
                texts,
                batch_size=batch_size,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
        return {
            "dense": out["dense_vecs"].tolist(),
            "sparse": out["lexical_weights"],
        }


_embedder: BGEEmbedder | None = None


def get_embedder() -> BGEEmbedder:
    global _embedder
    if _embedder is None:
        s = get_settings()
        _embedder = BGEEmbedder(s.bge_model_path, s.bge_device)
    return _embedder
