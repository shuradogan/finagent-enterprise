"""Token price table used for cost reporting in eval runs.

Values are USD per 1M tokens (input, output) - list prices at the time of writing.
Prices change; verify against provider pricing pages and override with the
FINAGENT_PRICING env var (JSON: {"model": [in, out]}) when needed.
"""

from __future__ import annotations

import json
import os

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "mock": (0.0, 0.0),
}


def _table() -> dict[str, tuple[float, float]]:
    table = dict(PRICES_PER_MTOK)
    override = os.getenv("FINAGENT_PRICING")
    if override:
        table.update({k: tuple(v) for k, v in json.loads(override).items()})
    return table


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    table = _table()
    price = table.get(model)
    if price is None:  # longest-prefix match: "claude-sonnet-4-5-20250929" -> "claude-sonnet-4-5"
        matches = [k for k in table if model.startswith(k)]
        price = table[max(matches, key=len)] if matches else (0.0, 0.0)
    return round(input_tokens / 1e6 * price[0] + output_tokens / 1e6 * price[1], 8)
