"""Human-in-the-loop gate for write tools.

Flow
----
1. Agent calls a write tool without `confirmation`  ->  server answers
   `{"status": "confirmation_required", "action_id", "summary", "expires_at"}`.
2. The orchestrator stores a PendingAction and asks the *user* (button or explicit
   "onaylıyorum" turn - never the model).
3. On approval the orchestrator signs (action_id, tool, args, customer, expiry) with
   a shared HMAC secret and re-invokes the tool with that token.
4. The server verifies signature, expiry, argument binding and single use.

The model never sees the secret or the token, so neither a jailbroken model nor
an injected document can complete a write on its own.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid
from typing import Any


def canonical(tool: str, args: dict[str, Any], customer_id: str) -> str:
    clean = {k: v for k, v in args.items() if k not in ("confirmation", "customer_id")}
    return json.dumps({"tool": tool, "customer_id": customer_id, "args": clean}, sort_keys=True,
                      ensure_ascii=False, separators=(",", ":"))


class ConfirmationGate:
    def __init__(self, secret: str, ttl_s: int = 300):
        self._secret = secret.encode("utf-8")
        self.ttl_s = ttl_s
        self._used: set[str] = set()

    # -- server side -----------------------------------------------------------
    def request(self, tool: str, args: dict[str, Any], customer_id: str, summary: str) -> dict[str, Any]:
        return {
            "status": "confirmation_required",
            "action_id": f"act_{uuid.uuid4().hex[:12]}",
            "tool": tool,
            "arguments": args,          # canonical args the token will be bound to
            "summary": summary,
            "expires_at": int(time.time()) + self.ttl_s,
        }

    def verify(self, confirmation: dict[str, Any] | None, tool: str, args: dict[str, Any],
               customer_id: str) -> tuple[bool, str]:
        if not confirmation:
            return False, "missing"
        try:
            action_id = str(confirmation["action_id"])
            expires_at = int(confirmation["expires_at"])
            token = str(confirmation["token"])
        except (KeyError, TypeError, ValueError):
            return False, "malformed"
        if expires_at < time.time():
            return False, "expired"
        if action_id in self._used:
            return False, "replayed"
        expected = self.sign(action_id, tool, args, customer_id, expires_at)
        if not hmac.compare_digest(expected, token):
            return False, "bad_signature"
        self._used.add(action_id)
        return True, "ok"

    # -- orchestrator side (only after explicit user approval) -----------------
    def sign(self, action_id: str, tool: str, args: dict[str, Any], customer_id: str, expires_at: int) -> str:
        msg = f"{action_id}|{expires_at}|{canonical(tool, args, customer_id)}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def confirmation_for(self, action_id: str, tool: str, args: dict[str, Any], customer_id: str,
                         expires_at: int) -> dict[str, Any]:
        return {"action_id": action_id, "expires_at": expires_at,
                "token": self.sign(action_id, tool, args, customer_id, expires_at)}
