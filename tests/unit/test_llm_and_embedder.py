"""Unit tests for OllamaClient and BGEEmbedder using mocked transport/model."""

from __future__ import annotations

import json
import pytest

from app.core.exceptions import LLMError
from app.domain.models import Message, Role
from app.rag.embedder import BGEEmbedder, _to_dense_list, _to_sparse_dict
from app.services.llm_client import OllamaClient


class _FakeStreamResponse:
    def __init__(self, lines: list[str], status_code: int = 200):
        self._lines = lines
        self.status_code = status_code

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx

            req = httpx.Request("POST", "http://localhost:11434/api/chat")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError("HTTP error", request=req, response=resp)

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakePostResponse:
    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx

            req = httpx.Request("POST", "http://localhost:11434/api/chat")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError("HTTP error", request=req, response=resp)

    def json(self):
        return self._payload


class _FakeAsyncClient:
    def __init__(self, stream_lines=None, post_payload=None, status_code=200, fail_warm_up=False):
        self.stream_lines = stream_lines or []
        self.post_payload = post_payload or {"message": {"content": "rewritten"}}
        self.status_code = status_code
        self.fail_warm_up = fail_warm_up

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def stream(self, method: str, url: str, json: dict | None = None):
        return _FakeStreamResponse(self.stream_lines, status_code=self.status_code)

    async def post(self, url: str, json: dict | None = None):
        if self.fail_warm_up:
            raise RuntimeError("warm up failed")
        return _FakePostResponse(self._payload if hasattr(self, "_payload") else self.post_payload, status_code=self.status_code)


@pytest.mark.asyncio
async def test_ollama_client_stream_and_generate(monkeypatch):
    import httpx

    lines = [
        json.dumps({"message": {"content": "سلام "}}),
        json.dumps({"message": {"content": "دوست من"}}),
        json.dumps({"done": True}),
    ]
    fake_client = _FakeAsyncClient(
        stream_lines=lines,
        post_payload={"message": {"content": "  'شهریه دوره کودکان'  "}},
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout=None: fake_client)

    client = OllamaClient(base_url="http://localhost:11434", model="gemma3:12b")
    chunks = [c async for c in client.stream([Message(role=Role.USER, content="hi")])]
    assert chunks == ["سلام ", "دوست من"]

    gen = await client.generate([Message(role=Role.USER, content="rewrite me")])
    assert gen == "'شهریه دوره کودکان'"
    assert await client.warm_up() is True


@pytest.mark.asyncio
async def test_ollama_client_raises_llm_error_on_invalid_json(monkeypatch):
    import httpx

    fake_client = _FakeAsyncClient(stream_lines=["not-a-json-line"])
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout=None: fake_client)

    client = OllamaClient(base_url="http://localhost:11434", model="gemma3:12b")
    with pytest.raises(LLMError):
        async for _ in client.stream([Message(role=Role.USER, content="hi")]):
            pass


def test_embedder_normalizers_and_encode(monkeypatch):
    class _DummyModel:
        def encode(self, text, batch_size=16, return_dense=True, return_sparse=True, return_colbert_vecs=False):
            if isinstance(text, list):
                return {
                    "dense_vecs": [[0.1, 0.2], [0.3, 0.4]],
                    "lexical_weights": [{"1": 0.5}, {"2": 0.7}],
                }
            return {
                "dense_vecs": [[0.25, 0.75]],
                "lexical_weights": [{"101": 1.2, "202": 0.4}],
            }

    import app.rag.embedder as emb_mod

    monkeypatch.setattr(emb_mod, "_make_bge_model", lambda path, device: _DummyModel())
    embedder = BGEEmbedder(model_path="./bge-m3", device="cpu")

    q_vec = embedder.encode_query("قیمت دوره")
    assert q_vec["dense"] == [0.25, 0.75]
    assert q_vec["sparse"] == {"101": 1.2, "202": 0.4}

    b_vec = embedder.encode_batch(["سوال ۱", "سوال ۲"])
    assert len(b_vec["dense"]) == 2
    assert len(b_vec["sparse"]) == 2

    assert _to_dense_list([1, 2]) == [1.0, 2.0]
    assert _to_sparse_dict(None) == {}
