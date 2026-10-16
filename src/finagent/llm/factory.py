"""Provider factory - the only place that knows concrete client classes."""

from __future__ import annotations

from typing import Any

from finagent.config import Provider, Settings, get_settings
from finagent.llm.base import LLMClient


def make_llm(provider: Provider | None = None, settings: Settings | None = None, **kw: Any) -> LLMClient:
    settings = settings or get_settings()
    provider = provider or settings.llm_provider
    if provider == "azure_openai":
        from finagent.llm.azure_openai import AzureOpenAIClient

        return AzureOpenAIClient(settings, **kw)
    if provider == "gemini":
        from finagent.llm.gemini import GeminiClient

        return GeminiClient(settings, **kw)
    if provider == "claude":
        from finagent.llm.claude import ClaudeClient

        return ClaudeClient(settings, **kw)
    if provider == "mock":
        from finagent.llm.mock import MockLLM

        return MockLLM(**kw)
    raise ValueError(f"unknown provider: {provider}")
