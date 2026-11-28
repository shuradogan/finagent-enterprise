"""Central configuration (12-factor: everything comes from env / .env)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("FINAGENT_DATA_DIR", str(ROOT_DIR / "data")))

Provider = Literal["azure_openai", "gemini", "claude", "mock"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM ---
    llm_provider: Provider = "mock"
    temperature: float = 0.0
    max_output_tokens: int = 800
    request_timeout_s: float = 60.0

    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str = "gpt-4.1-mini"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-5"

    # --- Retrieval ---
    database_url: str = "postgresql://finagent:finagent@localhost:5432/finagent"
    vector_backend: Literal["memory", "pgvector", "azure_search"] = "memory"
    embedding_provider: Literal["hash", "azure_openai", "gemini"] = "hash"
    embedding_dim: int = 1536
    reranker: Literal["none", "lexical", "cross_encoder", "llm"] = "lexical"
    retrieval_k_dense: int = 20
    retrieval_k_sparse: int = 20
    retrieval_k_final: int = 5

    azure_search_endpoint: str = ""
    azure_search_api_key: str = ""
    azure_search_index: str = "finagent-docs"
    azure_search_semantic: bool = True

    # --- Conversation / context ---
    token_budget: int = 6000
    history_keep_turns: int = 6
    summarize_after_turns: int = 8
    checkpointer: Literal["memory", "postgres"] = "memory"

    # --- MCP ---
    mcp_transport: Literal["inprocess", "stdio"] = "inprocess"

    # --- Security ---
    confirmation_secret: str = Field(default="dev-only-secret", repr=False)
    confirmation_ttl_s: int = 300
    injection_threshold: float = 0.6
    guardrails_enabled: bool = True

    # --- API ---
    api_key: str = Field(default="", repr=False)

    # --- Observability ---
    trace_dir: str = "traces"

    # --- Voice ---
    stt_backend: Literal["azure_openai", "local_whisper"] = "local_whisper"
    whisper_model: str = "small"
    azure_openai_whisper_deployment: str = "whisper"
    tts_backend: Literal["azure_openai", "gtts"] = "gtts"
    azure_openai_tts_deployment: str = "tts"
    tts_voice: str = "alloy"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
