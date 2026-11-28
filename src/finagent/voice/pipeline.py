"""Voice channel: audio -> Whisper -> FinAgent graph -> TTS -> audio.

The voice channel goes through exactly the same graph and guardrails as text.
A spoken "evet onaylıyorum" confirms a pending write via the same deterministic
confirmation path as the chat channel.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from finagent.graph import FinAgent, TurnResult
from finagent.voice.stt import STT, Transcript
from finagent.voice.tts import TTS, speakable


@dataclass
class VoiceTurn:
    transcript: Transcript
    turn: TurnResult
    audio: bytes | None
    audio_mime: str
    timings_ms: dict[str, float]


class VoicePipeline:
    def __init__(self, agent: FinAgent, stt: STT, tts: TTS | None):
        self.agent, self.stt, self.tts = agent, stt, tts

    def handle(self, session_id: str, customer_id: str, audio: bytes, filename: str = "audio.wav",
               synthesize: bool = True) -> VoiceTurn:
        t0 = time.perf_counter()
        transcript = self.stt.transcribe(audio, filename)
        t1 = time.perf_counter()
        if not transcript.text:
            transcript.text = "..."
        turn = self.agent.run_turn(session_id, customer_id, transcript.text)
        t2 = time.perf_counter()
        out_audio = self.tts.synthesize(speakable(turn.answer.answer)) if (synthesize and self.tts) else None
        t3 = time.perf_counter()
        timings = {"stt": (t1 - t0) * 1000, "agent": (t2 - t1) * 1000, "tts": (t3 - t2) * 1000}
        self.agent.tracer.log("voice_turn", session_id, **{f"{k}_ms": round(v, 1) for k, v in timings.items()})
        return VoiceTurn(transcript, turn, out_audio, self.tts.mime if self.tts else "", timings)
