#!/usr/bin/env python3
"""Benchmark with RAG context — simulates production flow."""
import asyncio
import json
import sys
import time
from pathlib import Path

from app.core.config import get_settings
from app.domain.models import Conversation
from app.domain.prompts import build_messages
from app.rag.embedder import get_embedder
from app.rag.qdrant_store import QdrantStore
from app.rag.retriever import Retriever
from app.services.llm_client import OllamaClient


async def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "aya-expanse:8b"
    settings = get_settings()
    settings.ollama_model = model

    print(f"Model: {model}")
    print("Loading retriever...")
    store = QdrantStore(
        url=settings.qdrant_url,
        collection_name=settings.collection_name,
        dense_threshold=settings.dense_threshold,
        relative_gap=settings.relative_gap,
    )
    embedder = get_embedder()
    retriever = Retriever(store, embedder, top_k=settings.retrieval_top_k)
    llm = OllamaClient(
        base_url=settings.ollama_url,
        model=model,
        keep_alive=-1,
    )

    # Load benchmark
    questions = [l.strip() for l in Path("benchmark.txt").read_text().splitlines() if l.strip()]
    print(f"Questions: {len(questions)}\n")

    out_path = Path(f"benchmark_results/{model.replace(':','_')}_rag.txt")
    out_path.parent.mkdir(exist_ok=True)
    out = out_path.open("w", encoding="utf-8")
    out.write(f"Model: {model}\nBenchmark: with RAG\n\n")

    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q[:50]}...")
        try:
            items = await retriever.retrieve(q)
            context = retriever.format_context(items)
            conv = Conversation()
            msgs = build_messages(
                conversation=conv,
                context_text=context,
                user_message=q,
                support_whatsapp_fa=settings.support_whatsapp_fa,
                history_limit=0,
            )

            t0 = time.time()
            full = ""
            async for tok in llm.stream(msgs):
                full += tok
            elapsed = time.time() - t0

            out.write(f"──────── Q{i} ────────\n")
            out.write(f"Q: {q}\n")
            out.write(f"Retrieved: {len(items)} items\n")
            out.write(f"A: {full}\n")
            out.write(f"[elapsed: {elapsed:.1f}s]\n\n")
            out.flush()
        except Exception as e:
            out.write(f"──────── Q{i} ────────\nQ: {q}\nERROR: {e}\n\n")
            out.flush()

    out.close()
    print(f"\n✅ Done: {out_path}")

asyncio.run(main())
