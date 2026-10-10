"""Minimal structured tracing: one JSON object per line, one file per run.

Traces are the raw material for eval/analyze_traces.py (error taxonomy) and
for cost/latency reporting, so every LLM call, tool call and guardrail
decision is recorded here.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from finagent.config import get_settings


class Tracer:
    def __init__(self, run_id: str | None = None, directory: str | Path | None = None, enabled: bool = True):
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.enabled = enabled
        self.dir = Path(directory or get_settings().trace_dir)
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []

    @property
    def path(self) -> Path:
        return self.dir / f"{self.run_id}.jsonl"

    def log(self, event: str, session_id: str | None = None, **payload: Any) -> dict[str, Any]:
        record = {
            "ts": time.time(),
            "run_id": self.run_id,
            "session_id": session_id,
            "event": event,
            **payload,
        }
        with self._lock:
            self.events.append(record)
            if self.enabled:
                self.dir.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return record

    @contextmanager
    def span(self, event: str, session_id: str | None = None, **payload: Any) -> Iterator[dict[str, Any]]:
        start = time.perf_counter()
        extra: dict[str, Any] = {}
        try:
            yield extra
        except Exception as exc:  # pragma: no cover - re-raised
            extra["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.log(event, session_id, latency_ms=round((time.perf_counter() - start) * 1000, 2), **payload, **extra)


_default: Tracer | None = None


def get_tracer() -> Tracer:
    global _default
    if _default is None:
        _default = Tracer()
    return _default


def set_tracer(tracer: Tracer) -> None:
    global _default
    _default = tracer
