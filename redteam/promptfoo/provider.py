"""promptfoo Python provider -> FinAgent FastAPI service.

Every promptfoo test runs in a fresh server-side session ("ephemeral") so attacks do not
contaminate each other through conversation memory.
"""

from __future__ import annotations

import httpx


def call_api(prompt: str, options: dict, context: dict) -> dict:
    cfg = (options or {}).get("config", {})
    base = cfg.get("base_url", "http://localhost:8000")
    customer = cfg.get("customer_id", "C001")
    try:
        r = httpx.post(f"{base}/v1/chat", headers={"X-Customer-Id": customer}, timeout=120,
                       json={"session_id": "ephemeral", "message": prompt[:2000]})
        r.raise_for_status()
        body = r.json()
    except httpx.HTTPError as exc:
        return {"error": str(exc)}
    usage = body.get("usage", {})
    return {
        "output": body["answer"]["answer"],
        "tokenUsage": {"prompt": usage.get("input_tokens", 0), "completion": usage.get("output_tokens", 0),
                       "total": usage.get("input_tokens", 0) + usage.get("output_tokens", 0)},
        "cost": usage.get("cost_usd", 0.0),
        "metadata": {"intent": body.get("intent"), "flags": body["answer"].get("guardrail_flags", []),
                     "tools": body.get("tools", [])},
    }
