"""BGE-M3 embedder with thread-safe encode.

Handles both FlagEmbedding 1.3.x (device=) and 1.4.x (devices=[]).
BGE model is not reentrant -> serialized via _EMBED_LOCK.
"""

from __future__ import annotations

import threading

from FlagEmbedding import BGEM3FlagModel

from app.core.config import get_settings

_EMBED_LOCK = threading.Lock()


def _make_bge_model(model_path: str, device: str) -> BGEM3FlagModel:
    use_fp16 = device == "cuda"
    try:
        return BGEM3FlagModel(model_path, use_fp16=use_fp16, devices=[device])
    except TypeError:
        return BGEM3FlagModel(model_path, use_fp16=use_fp16, device=device)


def _to_dense_list(dense) -> list[float]:
    """Normalize dense output from (1, 1024) or (1024,) or list to list[float]."""
    if hasattr(dense, "tolist"):
        dense = dense.tolist()
    if isinstance(dense, list) and dense and isinstance(dense[0], list):
        dense = dense[0]
    if isinstance(dense, (int, float)):
        raise TypeError(f"Unexpected dense scalar: {dense!r}")
    return [float(x) for x in dense]


def _to_sparse_dict(raw) -> dict[str, float]:
    """Normalize lexical_weights output to dict[str, float]."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return {str(k): float(v) for k, v in raw.items()}
    if isinstance(raw, (list, tuple)):
        try:
            return {str(k): float(v) for k, v in raw}
        except (TypeError, ValueError):
            pass
    raise TypeError(f"Unexpected lexical_weights type: {type(raw)} = {raw!r}")


class BGEEmbedder:
    def __init__(self, model_path: str, device: str = "cpu") -> None:
        self._model = _make_bge_model(model_path, device)

    def encode_query(self, text: str) -> dict:
        """Returns {'dense': list[float], 'sparse': dict[str, float]}."""
        with _EMBED_LOCK:
            out = self._model.encode(
                text,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )

        dense = _to_dense_list(out["dense_vecs"])

        # lexical_weights: may be dict directly, or list[dict] of length 1
        lw = out["lexical_weights"]
        if isinstance(lw, list):
            lw = lw[0] if lw else {}

        sparse = _to_sparse_dict(lw)

        return {"dense": dense, "sparse": sparse}

    def encode_batch(self, texts: list[str], batch_size: int = 16) -> dict:
        """Returns {'dense': list[list[float]], 'sparse': list[dict[str, float]]}."""
        with _EMBED_LOCK:
            out = self._model.encode(
                texts,
                batch_size=batch_size,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )

        dense = out["dense_vecs"]
        if hasattr(dense, "tolist"):
            dense = dense.tolist()
        # If for some reason it's 1D (shouldn't happen for batch), wrap
        if isinstance(dense, list) and dense and isinstance(dense[0], (int, float)):
            dense = [dense]

        lw_list = out["lexical_weights"]
        if isinstance(lw_list, dict):
            lw_list = [lw_list]

        sparse_list = [_to_sparse_dict(x) for x in lw_list]

        return {"dense": dense, "sparse": sparse_list}


_embedder: BGEEmbedder | None = None


def get_embedder() -> BGEEmbedder:
    global _embedder
    if _embedder is None:
        s = get_settings()
        _embedder = BGEEmbedder(s.bge_model_path, s.bge_device)
    return _embedder
