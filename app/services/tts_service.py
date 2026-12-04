"""AvalAI TTS — async client (httpx.AsyncClient).

POST {base_url}/audio/speech with model=gemini-3.8-flash-tts.
Returns WAV bytes ready for <audio> playback.

No local concurrency cap: AvalAI runs remotely. If the provider rate-limits
us, it returns HTTP 429 and we surface it as a TTSError (retry logic can be
added later if needed).
"""

from __future__ import annotations

import logging

import httpx

from app.core.config import get_settings
from app.core.exceptions import TTSError

log = logging.getLogger(__name__)


class TTSService:
    # Map legacy speaker names → OpenAI voice names
    _LEGACY_SPEAKER_MAP = {
        "zephyr": "coral",
        "kore": "marin",
        "puck": "nova",
        "charon": "onyx",
        "aoede": "shimmer",
        "fenrir": "fable",
    }

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.avalai.ir/v1",
        model: str = "gemini-3.8-flash-tts",
        default_voice: str = "marin",
        response_format: str = "wav",
        timeout: float = 60.0,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._default_voice = default_voice
        self._response_format = response_format
        self._timeout = timeout

    @property
    def default_format(self) -> str:
        return self._response_format

    async def generate_audio(
        self,
        text: str,
        voice: str | None = None,
        instructions: str | None = None,
        response_format: str | None = None,
        speed: float | None = None,
    ) -> bytes:
        if not self._api_key:
            raise TTSError("AVALAI_API_KEY not configured")

        text = (text or "").strip()
        if not text:
            raise TTSError("Empty text")
        if len(text) > 4096:
            text = text[:4096]

        voice = self._normalize_voice(voice or self._default_voice)
        fmt = (response_format or self._response_format).lower()

        payload: dict = {
            "model": self._model,
            "input": text,
            "voice": voice,
            "response_format": fmt,
        }
        if instructions:
            payload["instructions"] = instructions
        if speed is not None:
            payload["speed"] = float(speed)

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "audio/*",
        }

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    f"{self._base_url}/audio/speech",
                    json=payload,
                    headers=headers,
                )
        except httpx.HTTPError as e:
            log.error("tts_network_error", extra={"err": str(e)[:200]})
            raise TTSError(f"TTS network error: {e}") from e

        if resp.status_code != 200:
            body = resp.text[:500] if resp.text else "(empty)"
            log.error("tts_http_error", extra={"status": resp.status_code})
            raise TTSError(f"TTS error {resp.status_code}: {body}")

        audio = resp.content
        if not audio:
            raise TTSError("TTS returned empty audio")
        return audio

    @classmethod
    def _normalize_voice(cls, voice) -> str:
        if isinstance(voice, dict):
            return voice  # type: ignore[return-value]
        if not isinstance(voice, str) or not voice.strip():
            return "coral"
        return cls._LEGACY_SPEAKER_MAP.get(voice.strip().lower(), voice.strip())


_tts: TTSService | None = None


def get_tts_service() -> TTSService:
    global _tts
    if _tts is None:
        s = get_settings()
        _tts = TTSService(
            api_key=s.avalai_api_key,
            base_url=s.avalai_base_url,
            model=s.avalai_model,
            default_voice=s.tts_default_voice,
        )
    return _tts
