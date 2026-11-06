"""Synchronous facade over one or more MCP servers.

LangGraph nodes, Streamlit and the eval harness are synchronous, so MCP's async
client sessions live on a background event loop (anyio blocking portal) and are
kept open for the lifetime of the client - no reconnect per call.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import sys
import time
from typing import Any

from anyio.from_thread import start_blocking_portal
from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters

from finagent.config import Settings, get_settings
from finagent.llm.base import ToolSpec
from finagent.mcp_servers import ConfirmationGate, MockBackend
from finagent.mcp_servers.core_banking import create_core_banking_server
from finagent.mcp_servers.orders import create_orders_server
from finagent.tracing import Tracer, get_tracer

#: parameters filled by the orchestrator, never by the model
SYSTEM_BOUND_PARAMS = ("confirmation",)


def _attr(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return default


class MCPToolClient:
    def __init__(self, servers: dict[str, Any], tracer: Tracer | None = None):
        self.tracer = tracer
        self._stack = contextlib.ExitStack()
        self._portal = self._stack.enter_context(start_blocking_portal())
        self._clients: dict[str, Any] = {}
        self.specs: dict[str, ToolSpec] = {}
        try:
            for name, target in servers.items():
                self._clients[name] = self._stack.enter_context(
                    self._portal.wrap_async_context_manager(Client(target)))
            for server_name, client in self._clients.items():
                listed = self._portal.call(client.list_tools)
                for t in listed.tools:
                    ann = _attr(t, "annotations")
                    read_only = _attr(ann, "read_only_hint", "readOnlyHint", default=False) if ann else False
                    self.specs[t.name] = ToolSpec(
                        name=t.name, description=t.description or "", server=server_name,
                        parameters=_attr(t, "input_schema", "inputSchema", default={}), write=not read_only)
        except Exception:
            self.close()
            raise

    # ------------------------------------------------------------------ specs
    def llm_specs(self, names: list[str] | None = None, hide: tuple[str, ...] = ()) -> list[ToolSpec]:
        """Tool specs as shown to the model: system-bound params removed from the schema."""
        out = []
        for name, spec in self.specs.items():
            if names is not None and name not in names:
                continue
            params = copy.deepcopy(spec.parameters)
            for p in (*SYSTEM_BOUND_PARAMS, *hide):
                params.get("properties", {}).pop(p, None)
                if p in params.get("required", []):
                    params["required"] = [r for r in params["required"] if r != p]
            out.append(spec.model_copy(update={"parameters": params}))
        return out

    # ------------------------------------------------------------------- call
    def call(self, tool: str, arguments: dict[str, Any], session_id: str | None = None) -> dict[str, Any]:
        spec = self.specs.get(tool)
        if spec is None:
            return {"error": f"unknown_tool:{tool}"}
        client = self._clients[spec.server]
        start = time.perf_counter()
        try:
            res = self._portal.call(client.call_tool, tool, arguments)
            payload = self._parse(res)
        except Exception as exc:  # noqa: BLE001 - surface transport errors as tool errors
            payload = {"error": f"transport:{type(exc).__name__}: {exc}"}
        (self.tracer or get_tracer()).log(
            "tool_call", session_id, tool=tool, server=spec.server, write=spec.write,
            args={k: v for k, v in arguments.items() if k != "confirmation"},
            confirmed="confirmation" in arguments,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            status=payload.get("status") if isinstance(payload, dict) else None,
            error=payload.get("error") if isinstance(payload, dict) else None,
        )
        return payload

    @staticmethod
    def _parse(res: Any) -> dict[str, Any]:
        structured = _attr(res, "structured_content", "structuredContent")
        text = "".join(getattr(c, "text", "") for c in (res.content or []))
        if _attr(res, "is_error", "isError", default=False):
            return {"error": text or "tool_error"}
        if isinstance(structured, dict) and structured:
            return structured.get("result", structured) if set(structured) == {"result"} else structured
        try:
            val = json.loads(text)
            return val if isinstance(val, dict) else {"result": val}
        except json.JSONDecodeError:
            return {"result": text}

    def close(self) -> None:
        self._stack.close()

    def __enter__(self) -> "MCPToolClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def build_mcp_client(settings: Settings | None = None, *, backend: MockBackend | None = None,
                     gate: ConfirmationGate | None = None, require_confirmation: bool = True,
                     tracer: Tracer | None = None) -> tuple[MCPToolClient, MockBackend, ConfirmationGate]:
    settings = settings or get_settings()
    backend = backend or MockBackend()
    gate = gate or ConfirmationGate(settings.confirmation_secret, settings.confirmation_ttl_s)
    if settings.mcp_transport == "stdio":
        env = {**os.environ, "CONFIRMATION_SECRET": settings.confirmation_secret}
        servers: dict[str, Any] = {
            "core_banking": StdioServerParameters(command=sys.executable,
                                                  args=["-m", "finagent.mcp_servers.core_banking"], env=env),
            "orders": StdioServerParameters(command=sys.executable, args=["-m", "finagent.mcp_servers.orders"],
                                            env=env),
        }
    else:
        servers = {
            "core_banking": create_core_banking_server(backend, gate, require_confirmation),
            "orders": create_orders_server(backend, gate, require_confirmation),
        }
    return MCPToolClient(servers, tracer=tracer), backend, gate
