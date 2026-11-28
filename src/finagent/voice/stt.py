"""Speech-to-text: local Whisper (faster-whisper / openai-whisper) or Azure OpenAI Whisper deployment."""

from __future__ import annotations

import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from finagent.config import Settings, get_settings


@dataclass
class Transcript:
    text: str
    language: str = "tr"
    duration_s: float | None = None


class STT(ABC):
    @abstractmethod
    def transcribe(self, audio: bytes, filename: str = "audio.wav") -> Transcript: ...


class LocalWhisperSTT(STT):
    """faster-whisper (CTranslate2, int8 on CPU) with fallback to the reference openai-whisper package."""

    def __init__(self, model_size: str = "small"):
        self.model_size = model_size
        self._model = None
        self._backend = ""

    def _load(self):
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            self._backend = "faster_whisper"
        except ImportError:
            import whisper

            self._model = whisper.load_model(self.model_size)
            self._backend = "openai_whisper"

    def transcribe(self, audio: bytes, filename: str = "audio.wav") -> Transcript:
        self._load()
        suffix = Path(filename).suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix) as fh:
            fh.write(audio)
            fh.flush()
            if self._backend == "faster_whisper":
                segments, info = self._model.transcribe(fh.name, language="tr", vad_filter=True, beam_size=5)
                text = " ".join(s.text.strip() for s in segments)
                return Transcript(text=text.strip(), language=info.language, duration_s=info.duration)
            res = self._model.transcribe(fh.name, language="tr", fp16=False)
            return Transcript(text=res["text"].strip(), language=res.get("language", "tr"))


class AzureWhisperSTT(STT):
    def __init__(self, settings: Settings):
        from openai import AzureOpenAI

        self.client = AzureOpenAI(azure_endpoint=settings.azure_openai_endpoint,
                                  api_key=settings.azure_openai_api_key,
                                  api_version=settings.azure_openai_api_version)
        self.deployment = settings.azure_openai_whisper_deployment

    def transcribe(self, audio: bytes, filename: str = "audio.wav") -> Transcript:
        r = self.client.audio.transcriptions.create(model=self.deployment, file=(filename, audio), language="tr")
        return Transcript(text=r.text.strip())


def make_stt(settings: Settings | None = None) -> STT:
    settings = settings or get_settings()
    if settings.stt_backend == "azure_openai":
        return AzureWhisperSTT(settings)
    return LocalWhisperSTT(settings.whisper_model)
