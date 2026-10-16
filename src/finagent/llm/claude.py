"""Anthropic Claude client.

Structured output uses the forced-tool pattern: the JSON Schema becomes the
input_schema of a single tool and tool_choice forces the model to call it.
"""

from __future__ import annotations

import json
from typing import Any

from finagent.config import Settings
from finagent.llm.base import LLMClient, LLMResponse, Message, ToolSpec, Usage
from finagent.schemas import ToolCall


class ClaudeClient(LLMClient):
    provider = "claude"

    def __init__(self, settings: Settings, **kw: Any):
        from anthropic import Anthropic

        super().__init__(settings.claude_model, temperature=settings.temperature,
                         max_tokens=settings.max_output_tokens, **kw)
        self._client = Anthropic(api_key=settings.anthropic_api_key, timeout=settings.request_timeout_s,
                                 max_retries=0)

    @staticmethod
    def to_anthropic(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        out: list[dict[str, Any]] = []

        def push(role: str, blocks: list[dict[str, Any]]) -> None:
            # Anthropic expects alternating roles; merge consecutive same-role turns.
            if out and out[-1]["role"] == role:
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": role, "content": blocks})

        for m in messages:
            if m.role == "system":
                continue
            if m.role == "user":
                push("user", [{"type": "text", "text": m.content}])
            elif m.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                           for c in m.tool_calls]
                push("assistant", blocks or [{"type": "text", "text": "..."}])
            elif m.role == "tool":
                push("user", [{"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}])
        return system, out

    def _chat(self, messages: list[Message], tools: list[ToolSpec] | None, max_tokens: int) -> LLMResponse:
        system, msgs = self.to_anthropic(messages)
        kwargs: dict[str, Any] = dict(model=self.model, system=system, messages=msgs,
                                      max_tokens=max_tokens, temperature=self.temperature)
        if tools:
            kwargs["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                               for t in tools]
        r = self._client.messages.create(**kwargs)
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [ToolCall(id=b.id, name=b.name, arguments=dict(b.input or {}))
                 for b in r.content if b.type == "tool_use"]
        usage = Usage(input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens)
        return LLMResponse(content=text, tool_calls=calls, usage=usage, model=r.model)

    def _structured(self, messages, name, schema, max_tokens):
        system, msgs = self.to_anthropic(messages)
        r = self._client.messages.create(
            model=self.model, system=system, messages=msgs, max_tokens=max_tokens,
            temperature=self.temperature,
            tools=[{"name": name, "description": f"Return a {name} object.", "input_schema": schema}],
            tool_choice={"type": "tool", "name": name},
        )
        usage = Usage(input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens)
        for b in r.content:
            if b.type == "tool_use":
                return dict(b.input), usage
        return json.dumps({}), usage
