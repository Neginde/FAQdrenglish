"""TTS request schema."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1500)
    speaker: str = "auto"
    style: str = "Friendly, clear"
