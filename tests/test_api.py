import base64

import pytest
from fastapi.testclient import TestClient

from finagent.api import main
from finagent.config import Settings
from finagent.graph import FinAgent
from finagent.tracing import Tracer
from finagent.voice import STT, TTS, Transcript, VoicePipeline, speakable


class FakeSTT(STT):
    def __init__(self, text):
        self.text = text

    def transcribe(self, audio, filename="audio.wav"):
        return Transcript(text=self.text)


class FakeTTS(TTS):
    def synthesize(self, text):
        return text.encode("utf-8")


@pytest.fixture()
def client(tmp_path):
    main.app.state.agent = FinAgent(Settings(_env_file=None), tracer=Tracer(directory=tmp_path, enabled=False))
    with TestClient(main.app) as c:
        yield c
    del main.app.state.agent


H = {"X-Customer-Id": "C001"}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and "block_card" in body["tools"]


def test_chat_requires_identity(client):
    assert client.post("/v1/chat", json={"session_id": "abc", "message": "merhaba"}).status_code == 401


def test_chat_and_confirm_flow(client):
    r = client.post("/v1/chat", headers=H, json={"session_id": "api1", "message": "Kartımı kaybettim kapatın"})
    body = r.json()
    assert r.status_code == 200 and body["intent"] == "cards"
    action = body["answer"]["pending_action"]
    assert action and action["tool"] == "block_card"
    assert "args" not in body["tools"][0]

    done = client.post("/v1/confirm", headers=H,
                       json={"session_id": "api1", "action_id": action["id"], "approve": True}).json()
    assert "kapatıldı" in done["answer"]["answer"]


def test_other_customer_cannot_read_session(client):
    client.post("/v1/chat", headers=H, json={"session_id": "api2", "message": "merhaba"})
    r = client.get("/v1/sessions/api2/history", headers={"X-Customer-Id": "C002"})
    assert r.status_code == 403
    r = client.post("/v1/chat", headers={"X-Customer-Id": "C002"}, json={"session_id": "api2", "message": "selam"})
    assert r.status_code == 403


def test_voice_roundtrip(client):
    client.app.state.voice = VoicePipeline(client.app.state.agent, FakeSTT("EFT ücreti ne kadar?"), FakeTTS())
    r = client.post("/v1/voice", headers=H, data={"session_id": "v1"},
                    files={"audio": ("q.wav", b"RIFF....", "audio/wav")})
    body = r.json()
    assert r.status_code == 200 and body["transcript"] == "EFT ücreti ne kadar?"
    spoken = base64.b64decode(body["audio_base64"]).decode("utf-8")
    assert "#" not in spoken  # citations stripped before TTS


def test_speakable():
    assert speakable("Aidat %1,5 [ucret_tarifesi#F008]. (Evet / Hayır)").startswith("Aidat  yüzde".replace("  ", " "))
