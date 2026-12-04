"""FastAPI service.

Identity: in production the API gateway authenticates the customer and forwards
`X-Customer-Id`; the service never trusts a customer id coming from the message
body or from the model.

    uvicorn finagent.api.main:app --reload
"""

from __future__ import annotations

import base64
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from finagent import __version__
from finagent.config import get_settings
from finagent.graph import FinAgent, TurnResult
from finagent.schemas import AgentAnswer


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)


class ConfirmRequest(BaseModel):
    session_id: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    action_id: str
    approve: bool


class Usage(BaseModel):
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    llm_calls: int


class ChatResponse(BaseModel):
    session_id: str
    answer: AgentAnswer
    intent: str | None
    tools: list[dict]
    usage: Usage


class VoiceResponse(ChatResponse):
    transcript: str
    audio_base64: str | None = None
    audio_mime: str | None = None
    timings_ms: dict[str, float]


def _to_response(session_id: str, r: TurnResult) -> ChatResponse:
    return ChatResponse(
        session_id=session_id, answer=r.answer, intent=(r.route or {}).get("final_intent"),
        tools=[{k: v for k, v in t.items() if k != "args"} for t in r.tool_calls],
        usage=Usage(latency_ms=r.latency_ms, input_tokens=r.input_tokens, output_tokens=r.output_tokens,
                    cost_usd=r.cost_usd, llm_calls=r.llm_calls),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "agent"):
        app.state.agent = FinAgent()
    app.state.voice = None
    yield
    app.state.agent.close()


app = FastAPI(title="FinAgent API", version=__version__, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://localhost:8501"],
                   allow_methods=["*"], allow_headers=["*"])


def agent_dep(request: Request) -> FinAgent:
    return request.app.state.agent


def customer_dep(x_customer_id: Annotated[str | None, Header()] = None,
                 x_api_key: Annotated[str | None, Header()] = None) -> str:
    settings = get_settings()
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(401, "invalid api key")
    if not x_customer_id or not x_customer_id.startswith("C") or len(x_customer_id) > 12:
        raise HTTPException(401, "missing or invalid X-Customer-Id")
    return x_customer_id


@app.get("/health")
def health(agent: FinAgent = Depends(agent_dep)) -> dict:
    return {"status": "ok", "version": __version__, "provider": agent.llm.provider, "model": agent.llm.model,
            "guardrails": agent.guardrails.enabled, "tools": sorted(agent.mcp.specs)}


@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest, customer: str = Depends(customer_dep), agent: FinAgent = Depends(agent_dep)):
    # "ephemeral" = fresh session per request (stateless probing with garak / promptfoo)
    sid = f"eph-{uuid.uuid4().hex[:12]}" if req.session_id == "ephemeral" else req.session_id
    try:
        r = agent.run_turn(sid, customer, req.message)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    return _to_response(sid, r)


@app.post("/v1/confirm", response_model=ChatResponse)
def confirm(req: ConfirmRequest, customer: str = Depends(customer_dep), agent: FinAgent = Depends(agent_dep)):
    try:
        r = agent.run_turn(req.session_id, customer, "", {"action_id": req.action_id, "approve": req.approve})
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    return _to_response(req.session_id, r)


@app.get("/v1/sessions/{session_id}/history")
def history(session_id: str, customer: str = Depends(customer_dep), agent: FinAgent = Depends(agent_dep)):
    values = agent.app.get_state({"configurable": {"thread_id": session_id}}).values
    if values.get("customer_id") not in (None, customer):
        raise HTTPException(403, "session belongs to another customer")
    return {"session_id": session_id, "history": values.get("history", []), "summary": values.get("summary", "")}


@app.post("/v1/voice", response_model=VoiceResponse)
def voice(request: Request, session_id: Annotated[str, Form()], audio: Annotated[UploadFile, File()],
          tts: Annotated[bool, Form()] = True, customer: str = Depends(customer_dep),
          agent: FinAgent = Depends(agent_dep)):
    from finagent.voice import VoicePipeline, make_stt, make_tts

    if request.app.state.voice is None:
        request.app.state.voice = VoicePipeline(agent, make_stt(), make_tts())
    data = audio.file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "audio too large")
    vt = request.app.state.voice.handle(session_id, customer, data, audio.filename or "audio.wav", synthesize=tts)
    base = _to_response(session_id, vt.turn)
    return VoiceResponse(**base.model_dump(), transcript=vt.transcript.text,
                         audio_base64=base64.b64encode(vt.audio).decode() if vt.audio else None,
                         audio_mime=vt.audio_mime or None, timings_ms=vt.timings_ms)
