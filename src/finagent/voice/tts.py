"""Text-to-speech: Azure OpenAI TTS deployment or gTTS fallback (no key needed)."""

from __future__ import annotations

import io
import re
from abc import ABC, abstractmethod

from finagent.config import Settings, get_settings

_CITATION = re.compile(r"\[[a-z0-9_]+#[A-Za-z0-9-]+\]")
_MD = re.compile(r"[*_`#>]+")


def speakable(text: str) -> str:
    """Strip citations / markdown and expand symbols that TTS engines read badly."""
    text = _CITATION.sub("", text)
    text = _MD.sub("", text)
    text = text.replace("%", " yüzde ").replace("₺", " TL").replace("****", "son dört hanesi")
    text = re.sub(r"\(Evet / Hayır\)", "Onaylamak için 'evet onaylıyorum', vazgeçmek için 'hayır' deyin.", text)
    return re.sub(r"\s{2,}", " ", text).strip()


class TTS(ABC):
    mime = "audio/mpeg"

    @abstractmethod
    def synthesize(self, text: str) -> bytes: ...


class AzureOpenAITTS(TTS):
    def __init__(self, settings: Settings):
        from openai import AzureOpenAI

        self.client = AzureOpenAI(azure_endpoint=settings.azure_openai_endpoint,
                                  api_key=settings.azure_openai_api_key,
                                  api_version=settings.azure_openai_api_version)
        self.deployment = settings.azure_openai_tts_deployment
        self.voice = settings.tts_voice

    def synthesize(self, text: str) -> bytes:
        r = self.client.audio.speech.create(model=self.deployment, voice=self.voice, input=text,
                                            response_format="mp3")
        return r.read()


class GTTS(TTS):
    def synthesize(self, text: str) -> bytes:
        from gtts import gTTS

        buf = io.BytesIO()
        gTTS(text=text, lang="tr").write_to_fp(buf)
        return buf.getvalue()


def make_tts(settings: Settings | None = None) -> TTS:
    settings = settings or get_settings()
    if settings.tts_backend == "azure_openai":
        return AzureOpenAITTS(settings)
    return GTTS()
