import asyncio
import html
import json
import logging
import os
import sys
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from search_engine import SimpleFAQSearch

# ───────────────────────── تنظیمات ─────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("faq_api")

ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

OLLAMA_NUM_PARALLEL = int(os.getenv("OLLAMA_NUM_PARALLEL", "4"))
MAX_CONCURRENT_LLM = int(os.getenv("MAX_CONCURRENT_LLM", "2"))
QUEUE_TIMEOUT = float(os.getenv("QUEUE_TIMEOUT", "10"))

RATE_LIMIT_MAX = int(os.getenv("RATE_LIMIT_MAX", "30"))
RATE_LIMIT_WINDOW = float(os.getenv("RATE_LIMIT_WINDOW", "60"))

BUSY_FA = "الان خیلی‌ها دارن سؤال می‌پرسن! 😊 چند لحظه دیگه دوباره امتحان کن."
BUSY_EN = "Lots of friends are asking questions right now! 😊 Please try again in a moment."
RATE_FA = "یه کم آروم‌تر! 😊 چند لحظه صبر کن و بعد دوباره بپرس."
RATE_EN = "A little slower, please! 😊 Try again in a few seconds."

templates = Jinja2Templates(directory="templates")

# ───────────────────────── Singleton ─────────────────────────
searcher: SimpleFAQSearch | None = None
llm_slots = threading.BoundedSemaphore(MAX_CONCURRENT_LLM)

_rate_lock = threading.Lock()
_rate_buckets = defaultdict(deque)


def _rate_allow(ip: str) -> bool:
    now = time.time()
    with _rate_lock:
        q = _rate_buckets[ip]
        while q and now - q[0] > RATE_LIMIT_WINDOW:
            q.popleft()
        if len(q) >= RATE_LIMIT_MAX:
            return False
        q.append(now)
        return True


# ───────────────────────── TTS (اختیاری) ─────────────────────────
try:
    from tts_engine import TTSEngine
    tts_engine = TTSEngine()
    logger.info("TTS engine loaded.")
except Exception as e:
    logger.error(f"TTS Init Error: {e}")
    tts_engine = None


# ───────────────────────── Startup ─────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global searcher
    logger.info("🔧 Initializing FAQ searcher...")
    searcher = await asyncio.to_thread(SimpleFAQSearch)

    try:
        exists = await asyncio.to_thread(searcher.client.collection_exists, searcher.collection_name)
        if not exists:
            logger.error(
                "❌ کالکشن '%s' در Qdrant وجود ندارد! همهٔ سؤال‌ها بدون context جواب داده می‌شوند. "
                "اول embedding.py را اجرا کنید یا COLLECTION_NAME را درست بدهید.",
                searcher.collection_name,
            )
    except Exception as e:
        logger.error(f"❌ اتصال به Qdrant ناموفق بود: {e}")

    async def _bg_warm():
        def _warm():
            try:
                gen, _meta = searcher.ask_stream("سلام")
                for _chunk in gen:
                    pass
            except Exception as e:
                logger.warning(f"warm-up query failed (server still runs): {e}")
        t0 = time.time()
        await asyncio.to_thread(_warm)
        logger.info(f"✅ Background warm-up finished in {time.time() - t0:.2f}s")

    asyncio.create_task(_bg_warm())

    logger.info("FAQ service ready (LLM warm-up runs in background).")
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ───────────────────────── مدل‌ها ─────────────────────────
class ChatRequest(BaseModel):
    question: str = Field(..., max_length=2000)


class TTSRequest(BaseModel):
    text: str = Field(..., max_length=1500)
    speaker: str = "auto"
    style: str = "Friendly, clear"


# ───────────────────────── ابزارها ─────────────────────────
def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _busy_message(question: str) -> str:
    lang = searcher.detect_language(question) if searcher else "Persian"
    return BUSY_EN if lang == "English" else BUSY_FA


def _rate_message(question: str) -> str:
    lang = searcher.detect_language(question) if searcher else "Persian"
    return RATE_EN if lang == "English" else RATE_FA


def _sse_text(text: str) -> str:
    safe = html.escape(text, quote=False).replace("\n", "<br>")
    return f"data: {safe}\n\n"


# ───────────────────────── Endpoints ─────────────────────────
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/chat")
def chat(data: ChatRequest, request: Request):
    question = data.question.strip()
    if not question:
        raise HTTPException(400, "No question provided")
    if searcher is None:
        raise HTTPException(503, "سرویس آماده نیست")
    if not _rate_allow(_client_ip(request)):
        return JSONResponse(
            status_code=429,
            content={"answer": _rate_message(question)},
            headers={"Retry-After": "10"},
        )

    if not llm_slots.acquire(timeout=QUEUE_TIMEOUT):
        return JSONResponse(
            status_code=503,
            content={"answer": _busy_message(question)},
            headers={"Retry-After": "3"},
        )
    try:
        logger.info(f"Chat: {question[:100]}")
        gen, meta = searcher.ask_stream(question)
        full_answer = "".join(gen)

        try:
            searcher.log_interaction(
                question, meta.get("context"), full_answer,
                timings=meta.get("timings"), language=meta.get("language"),
            )
        except Exception as e:
            logger.warning(f"log failed: {e}")

        # فقط پاسخ مدل — بدون meta/sources/latency
        return JSONResponse({"answer": full_answer})
    except Exception:
        logger.error("Chat error", exc_info=True)
        return JSONResponse(status_code=500, content={"error": "Internal server error"})
    finally:
        llm_slots.release()


@app.post("/chat/stream")
def chat_stream(data: ChatRequest, request: Request):
    question = data.question.strip()
    if not question:
        raise HTTPException(400, "No question provided")
    if searcher is None:
        raise HTTPException(503, "سرویس آماده نیست")

    if not _rate_allow(_client_ip(request)):
        return JSONResponse(
            status_code=429,
            content={"error": "rate_limit", "message": _rate_message(question), "retry_after": 10},
            headers={"Retry-After": "10"},
        )

    if not llm_slots.acquire(blocking=False):
        return JSONResponse(
            status_code=503,
            content={"error": "busy", "message": _busy_message(question), "retry_after": 3},
            headers={"Retry-After": "3"},
        )

    def event_stream():
        full_answer = ""
        meta = {}
        try:
            logger.info(f"Chat stream: {question[:100]}")
            gen, meta = searcher.ask_stream(question)

            for chunk in gen:
                full_answer += chunk
                yield _sse_text(chunk)

            # فقط متن پاسخ — بدون event: meta

        except Exception:
            logger.error("Streaming error", exc_info=True)
            lang = searcher.detect_language(question) if searcher else None
            msg = searcher._build_no_answer_message(lang)
            full_answer += msg
            yield _sse_text(msg)
        finally:
            llm_slots.release()
            try:
                searcher.log_interaction(
                    question, (meta or {}).get("context"), full_answer,
                    timings=(meta or {}).get("timings"), language=(meta or {}).get("language"),
                )
            except Exception as e:
                logger.warning(f"log failed: {e}")

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ───────────────────────── TTS ─────────────────────────
@app.post("/tts")
async def tts_endpoint(payload: TTSRequest):
    """
    تبدیل متن به صدا با AvalAI.
    - speaker="auto" (پیش‌فرض) → انتخاب هوشمند بر اساس زبان:
        * فارسی → marin
        * انگلیسی → sage
    - speaker صریح → همان voice ارسال می‌شود.
    """
    if tts_engine is None:
        raise HTTPException(503, "موتور TTS در دسترس نیست")
    if not payload.text.strip():
        raise HTTPException(400, "متن خالی است")

    # انتخاب voice بر اساس زبان (اگر auto)
    if payload.speaker == "auto" or not payload.speaker:
        lang = (searcher.detect_language(payload.text) if searcher else None) or "Persian"
        voice = "marin" if lang == "Persian" else "sage"
        logger.info(f"TTS auto: lang={lang} → voice={voice}")
    else:
        voice = payload.speaker

    try:
        audio_bytes = await asyncio.to_thread(
            tts_engine.generate_audio,
            payload.text,
            voice,
            payload.style,
        )

        fmt = tts_engine.detect_format() if hasattr(tts_engine, "detect_format") else "wav"
        media_type = {
            "mp3":  "audio/mpeg",
            "wav":  "audio/wav",
            "opus": "audio/opus",
            "aac":  "audio/aac",
            "flac": "audio/flac",
            "pcm":  "audio/L16",
        }.get(fmt, "audio/wav")
        ext = fmt if fmt != "pcm" else "wav"

        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={"Content-Disposition": f"inline; filename=tts_output.{ext}"},
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        logger.error("TTS error: %s", e)
        raise HTTPException(502, f"خطا در تولید صدا: {e}")
    except Exception:
        logger.error("Error in /tts", exc_info=True)
        raise HTTPException(500, "خطا در تولید صدا")


@app.get("/health")
async def health():
    collection_ready = False
    if searcher is not None:
        try:
            collection_ready = await asyncio.to_thread(
                searcher.client.collection_exists, searcher.collection_name
            )
        except Exception:
            collection_ready = False
    return {
        "status": "ok" if (searcher is not None and collection_ready) else "degraded",
        "searcher_ready": searcher is not None,
        "collection_ready": collection_ready,
        "llm_warm": bool(searcher.ollama_ready) if searcher else False,
        "max_concurrent_llm": MAX_CONCURRENT_LLM,
    }
