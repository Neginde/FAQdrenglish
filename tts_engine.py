import os
import logging
import requests

logger = logging.getLogger(__name__)


class TTSEngine:
    """
    AvalAI TTS — POST /v1/audio/speech
    مدل: gemini-3.8-flash-tts
    خروجی: WAV (16-bit PCM, 24kHz, mono) — آماده پخش در <audio>
    """

    # نگاشت speakerهای قدیمی (Zephyr/Kore) به voiceهای OpenAI (coral/marin)
    _LEGACY_SPEAKER_MAP = {
        "zephyr": "coral",
        "kore":   "marin",
        "puck":   "nova",
        "charon": "onyx",
        "aoede":  "shimmer",
        "fenrir": "fable",
    }

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.avalai.ir/v1",
        model: str = "gemini-3.8-flash-tts",
        default_voice: str = "marin",
        response_format: str = "wav",
        timeout: int = 60,
    ):
        self.api_key = api_key or os.environ.get("AVALAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.default_voice = default_voice
        self.response_format = response_format
        self.timeout = timeout

    def generate_audio(
        self,
        text: str,
        voice: str | dict | None = None,
        instructions: str | None = None,
        response_format: str | None = None,
        speed: float | None = None,
    ) -> bytes:
        """
        متن را به صدا تبدیل می‌کند و بایت‌های WAV برمی‌گرداند.
        """
        if not self.api_key:
            raise RuntimeError("AVALAI_API_KEY تنظیم نشده است.")

        text = (text or "").strip()
        if not text:
            raise ValueError("متن ورودی خالی است.")
        if len(text) > 4096:
            text = text[:4096]

        voice = self._normalize_voice(voice or self.default_voice)
        fmt = (response_format or self.response_format).lower()

        payload = {
            "model": self.model,
            "input": text,
            "voice": voice,
            "response_format": fmt,
        }
        if instructions:
            payload["instructions"] = instructions
        if speed is not None:
            payload["speed"] = float(speed)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "audio/*",
        }

        url = f"{self.base_url}/audio/speech"
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
        except requests.RequestException as e:
            logger.error("TTS network error: %s", e)
            raise RuntimeError(f"خطا در ارتباط با سرویس TTS: {e}") from e

        if resp.status_code != 200:
            err_body = resp.text[:500] if resp.text else "(empty)"
            logger.error("TTS HTTP %s: %s", resp.status_code, err_body)
            raise RuntimeError(f"TTS error {resp.status_code}: {err_body}")

        audio = resp.content
        if not audio:
            raise RuntimeError("پاسخ TTS خالی بود.")
        return audio

    @classmethod
    def _normalize_voice(cls, voice):
        """speaker قدیمی (Zephyr) → voice جدید (coral). dict را دست‌نخورده برمی‌گرداند."""
        if isinstance(voice, dict):
            return voice
        if not isinstance(voice, str) or not voice.strip():
            return "coral"
        v = voice.strip()
        return cls._LEGACY_SPEAKER_MAP.get(v.lower(), v)

    def detect_format(self) -> str:
        return self.response_format
