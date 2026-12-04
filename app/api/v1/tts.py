"""TTS endpoint — AvalAI WAV output."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from app.api.deps import get_tts
from app.core.exceptions import TTSError
from app.domain.language import detect_language
from app.schemas.tts import TTSRequest

router = APIRouter(prefix="/tts", tags=["tts"])


@router.post("")
async def tts(
    body: TTSRequest,
    tts_service=Depends(get_tts),
):
    if not body.text.strip():
        raise HTTPException(400, "Empty text")

    voice = body.speaker
    if voice == "auto" or not voice:
        lang = detect_language(body.text)
        voice = "marin" if lang == "Persian" else "sage"

    try:
        audio = await tts_service.generate_audio(
            body.text, voice=voice, instructions=body.style
        )
    except TTSError as e:
        raise HTTPException(502, str(e))

    fmt = tts_service.default_format
    media = {
        "mp3": "audio/mpeg", "wav": "audio/wav", "opus": "audio/opus",
        "aac": "audio/aac", "flac": "audio/flac", "pcm": "audio/L16",
    }.get(fmt, "audio/wav")
    return Response(
        content=audio,
        media_type=media,
        headers={"Content-Disposition": f"inline; filename=tts.{fmt}"},
    )
