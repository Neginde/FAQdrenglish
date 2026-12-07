#!/usr/bin/env python3
"""Benchmark via ChatService (with social bypass + postprocessor)."""
import asyncio
import sys
import time
from pathlib import Path

from app.api.deps import _chat_service


async def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "aya-expanse:8b"
    print(f"Model: {model}")
    print("Loading chat service...")
    svc = _chat_service()

    bench_path = Path(__file__).parent / "benchmark.txt"
    questions = [l.strip() for l in bench_path.read_text().splitlines() if l.strip()]
    print(f"Questions: {len(questions)}\n")

    safe_model = model.replace(":", "_").replace("/", "_")
    out_path = Path(__file__).parent / "results" / f"{safe_model}_rag.txt"
    out_path.parent.mkdir(exist_ok=True)
    out = out_path.open("w", encoding="utf-8")
    out.write(f"Model: {model}\nBenchmark: via ChatService\n\n")

    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q[:50]}...")
        try:
            t0 = time.time()
            full = ""
            async for chunk in svc.handle_stream(
                conversation_id=None,
                user_message=q,
            ):
                # Skip the conversation_id tuple (not user-facing text)
                if isinstance(chunk, tuple):
                    continue
                full += chunk
            elapsed = time.time() - t0

            out.write(f"──────── Q{i} ────────\n")
            out.write(f"Q: {q}\n")
            out.write(f"A: {full}\n")
            out.write(f"[elapsed: {elapsed:.1f}s]\n\n")
            out.flush()
        except Exception as e:
            import traceback
            out.write(f"──────── Q{i} ────────\nQ: {q}\nERROR: {e}\n{traceback.format_exc()}\n\n")
            out.flush()

    out.close()
    print(f"\n✅ Done: {out_path}")


asyncio.run(main())
