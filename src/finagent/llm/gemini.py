"""Google Gemini client (google-genai SDK)."""

from __future__ import annotations

import json
from typing import Any

from finagent.config import Settings
from finagent.llm.base import LLMClient, LLMResponse, Message, ToolSpec, Usage, safe_json
from finagent.schemas import ToolCall


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, settings: Settings, **kw: Any):
        from google import genai
        from google.genai import types

        super().__init__(settings.gemini_model, temperature=settings.temperature,
                         max_tokens=settings.max_output_tokens, **kw)
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._t = types

    def _contents(self, messages: list[Message]) -> tuple[str, list[Any]]:
        t = self._t
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        contents: list[Any] = []
        for m in messages:
            if m.role == "user":
                contents.append(t.Content(role="user", parts=[t.Part.from_text(text=m.content)]))
            elif m.role == "assistant":
                parts = [t.Part.from_text(text=m.content)] if m.content else []
                parts += [t.Part(function_call=t.FunctionCall(id=c.id, name=c.name, args=c.arguments))
                          for c in m.tool_calls]
                contents.append(t.Content(role="model", parts=parts or [t.Part.from_text(text="...")]))
            elif m.role == "tool":
                payload = safe_json(m.content)
                part = t.Part.from_function_response(name=m.name or "tool", response={"result": payload})
                contents.append(t.Content(role="user", parts=[part]))
        return system, contents

    def _config(self, system: str, max_tokens: int, **extra: Any):
        t = self._t
        cfg: dict[str, Any] = dict(system_instruction=system or None, temperature=self.temperature,
                                   max_output_tokens=max_tokens, **extra)
        if "flash" in self.model:  # disable thinking on flash models: lower latency/cost for routing
            cfg["thinking_config"] = t.ThinkingConfig(thinking_budget=0)
        return t.GenerateContentConfig(**cfg)

    @staticmethod
    def _usage(r: Any) -> Usage:
        um = getattr(r, "usage_metadata", None)
        return Usage(input_tokens=getattr(um, "prompt_token_count", 0) or 0,
                     output_tokens=getattr(um, "candidates_token_count", 0) or 0)

    def _chat(self, messages: list[Message], tools: list[ToolSpec] | None, max_tokens: int) -> LLMResponse:
        t = self._t
        system, contents = self._contents(messages)
        extra: dict[str, Any] = {}
        if tools:
            extra["tools"] = [t.Tool(function_declarations=[
                t.FunctionDeclaration(name=s.name, description=s.description, parameters_json_schema=s.parameters)
                for s in tools])]
            extra["automatic_function_calling"] = t.AutomaticFunctionCallingConfig(disable=True)
        r = self._client.models.generate_content(model=self.model, contents=contents,
                                                 config=self._config(system, max_tokens, **extra))
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for cand in (r.candidates or [])[:1]:
            for i, part in enumerate(cand.content.parts or [] if cand.content else []):
                if part.function_call:
                    fc = part.function_call
                    calls.append(ToolCall(id=fc.id or f"call_{i}", name=fc.name, arguments=dict(fc.args or {})))
                elif part.text:
                    text_parts.append(part.text)
        return LLMResponse(content="".join(text_parts), tool_calls=calls, usage=self._usage(r), model=self.model)

    def _structured(self, messages, name, schema, max_tokens):
        system, contents = self._contents(messages)
        r = self._client.models.generate_content(
            model=self.model, contents=contents,
            config=self._config(system, max_tokens, response_mime_type="application/json",
                                response_json_schema=schema),
        )
        return (r.text or json.dumps({})), self._usage(r)
