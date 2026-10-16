"""Provider-agnostic LLM interface: chat + function calling + JSON-Schema structured output."""

from __future__ import annotations

import copy
import json
import time
from abc import ABC, abstractmethod
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from finagent.llm.pricing import estimate_cost
from finagent.schemas import ToolCall
from finagent.tracing import Tracer, get_tracer

T = TypeVar("T", bound=BaseModel)


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None  # tool name for role="tool"


class ToolSpec(BaseModel):
    """Function-calling contract. `parameters` is plain JSON Schema (from MCP inputSchema)."""

    name: str
    description: str
    parameters: dict[str, Any]
    write: bool = False
    server: str = ""


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class LLMResponse(BaseModel):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    model: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class StructuredOutputError(RuntimeError):
    pass


TRANSIENT_MARKERS = ("RateLimit", "Timeout", "APIConnection", "ServiceUnavailable", "InternalServer", "Overloaded")


def _is_transient(exc: Exception) -> bool:
    name = type(exc).__name__
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return any(m in name for m in TRANSIENT_MARKERS) or status in (408, 429, 500, 502, 503, 504, 529)


def inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve local $ref/$defs (Pydantic output) - some providers reject $ref in tool schemas."""
    schema = copy.deepcopy(schema)
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node and node["$ref"].startswith("#/$defs/"):
                target = copy.deepcopy(defs[node["$ref"].split("/")[-1]])
                return walk(target)
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


class LLMClient(ABC):
    provider: str = "base"

    def __init__(self, model: str, *, temperature: float = 0.0, max_tokens: int = 800,
                 tracer: Tracer | None = None, max_retries: int = 3):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tracer = tracer
        self.max_retries = max_retries

    # ---- provider hooks -------------------------------------------------
    @abstractmethod
    def _chat(self, messages: list[Message], tools: list[ToolSpec] | None, max_tokens: int) -> LLMResponse: ...

    @abstractmethod
    def _structured(self, messages: list[Message], name: str, schema: dict[str, Any],
                    max_tokens: int) -> tuple[str | dict[str, Any], Usage]: ...

    # ---- public API -----------------------------------------------------
    def chat(self, messages: list[Message], tools: list[ToolSpec] | None = None, *,
             max_tokens: int | None = None, meta: dict[str, Any] | None = None) -> LLMResponse:
        start = time.perf_counter()
        resp = self._retry(lambda: self._chat(messages, tools or None, max_tokens or self.max_tokens))
        resp.latency_ms = round((time.perf_counter() - start) * 1000, 2)
        resp.model = resp.model or self.model
        resp.cost_usd = estimate_cost(self.model, resp.usage.input_tokens, resp.usage.output_tokens)
        self._trace("llm_chat", resp.usage, resp.latency_ms, resp.cost_usd, meta,
                    tool_calls=[c.name for c in resp.tool_calls])
        return resp

    def structured(self, messages: list[Message], schema: type[T], *, max_tokens: int | None = None,
                   meta: dict[str, Any] | None = None) -> T:
        name = schema.__name__
        json_schema = inline_refs(schema.model_json_schema())
        msgs = list(messages)
        last_err: Exception | None = None
        for attempt in range(2):  # one repair round
            start = time.perf_counter()
            raw, usage = self._retry(lambda: self._structured(msgs, name, json_schema, max_tokens or self.max_tokens))
            latency = round((time.perf_counter() - start) * 1000, 2)
            cost = estimate_cost(self.model, usage.input_tokens, usage.output_tokens)
            try:
                data = raw if isinstance(raw, dict) else json.loads(_strip_fences(raw))
                obj = schema.model_validate(data)
                self._trace("llm_structured", usage, latency, cost, meta, schema=name, attempt=attempt)
                return obj
            except (ValidationError, json.JSONDecodeError) as exc:
                last_err = exc
                self._trace("llm_structured", usage, latency, cost, meta, schema=name, attempt=attempt,
                            error=f"schema_violation: {str(exc)[:300]}")
                msgs = msgs + [
                    Message(role="assistant", content=raw if isinstance(raw, str) else json.dumps(raw)),
                    Message(role="user", content=f"Çıktı şemaya uymuyor ({str(exc)[:300]}). "
                                                 f"Yalnızca şemaya uygun JSON döndür."),
                ]
        raise StructuredOutputError(f"{self.provider}: could not produce valid {name}: {last_err}")

    # ---- helpers --------------------------------------------------------
    def _retry(self, fn):
        delay = 1.0
        for attempt in range(self.max_retries):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001 - provider SDKs raise heterogenous errors
                if attempt == self.max_retries - 1 or not _is_transient(exc):
                    raise
                time.sleep(delay)
                delay *= 2

    def _trace(self, event: str, usage: Usage, latency_ms: float, cost: float,
               meta: dict[str, Any] | None, **extra: Any) -> None:
        tracer = self.tracer or get_tracer()
        meta = dict(meta or {})
        tracer.log(event, meta.pop("session_id", None), provider=self.provider, model=self.model,
                   input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                   latency_ms=latency_ms, cost_usd=cost, **meta, **extra)


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    return text.strip()


def safe_json(text: str | None) -> dict[str, Any]:
    if not text:
        return {}
    try:
        val = json.loads(text)
        return val if isinstance(val, dict) else {"value": val}
    except json.JSONDecodeError:
        return {"_raw": text}
