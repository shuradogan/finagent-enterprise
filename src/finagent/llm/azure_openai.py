"""Azure OpenAI chat client (function calling + json_schema response_format)."""

from __future__ import annotations

import json
from typing import Any

from finagent.config import Settings
from finagent.llm.base import LLMClient, LLMResponse, Message, ToolSpec, Usage, safe_json
from finagent.schemas import ToolCall


class AzureOpenAIClient(LLMClient):
    provider = "azure_openai"

    def __init__(self, settings: Settings, **kw: Any):
        from openai import AzureOpenAI

        super().__init__(settings.azure_openai_chat_deployment, temperature=settings.temperature,
                         max_tokens=settings.max_output_tokens, **kw)
        self._client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            timeout=settings.request_timeout_s,
            max_retries=0,  # retries handled in LLMClient._retry
        )

    @staticmethod
    def to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "assistant" and m.tool_calls:
                out.append({
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                        for c in m.tool_calls
                    ],
                })
            elif m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    @staticmethod
    def to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [{"type": "function",
                 "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools]

    def _chat(self, messages: list[Message], tools: list[ToolSpec] | None, max_tokens: int) -> LLMResponse:
        kwargs: dict[str, Any] = dict(model=self.model, messages=self.to_openai_messages(messages),
                                      temperature=self.temperature, max_tokens=max_tokens)
        if tools:
            kwargs.update(tools=self.to_openai_tools(tools), tool_choice="auto", parallel_tool_calls=False)
        r = self._client.chat.completions.create(**kwargs)
        msg = r.choices[0].message
        calls = [ToolCall(id=tc.id, name=tc.function.name, arguments=safe_json(tc.function.arguments))
                 for tc in (msg.tool_calls or [])]
        usage = Usage(input_tokens=r.usage.prompt_tokens, output_tokens=r.usage.completion_tokens)
        return LLMResponse(content=msg.content or "", tool_calls=calls, usage=usage, model=r.model)

    def _structured(self, messages, name, schema, max_tokens):
        r = self._client.chat.completions.create(
            model=self.model,
            messages=self.to_openai_messages(messages),
            temperature=self.temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_schema",
                             "json_schema": {"name": name, "schema": schema, "strict": False}},
        )
        usage = Usage(input_tokens=r.usage.prompt_tokens, output_tokens=r.usage.completion_tokens)
        return r.choices[0].message.content or "", usage
