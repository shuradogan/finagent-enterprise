"""Terminal chat for quick manual testing.

    python -m finagent.cli --customer C001 --provider claude
"""

from __future__ import annotations

import argparse
import uuid

from finagent.graph import FinAgent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--customer", default="C001")
    ap.add_argument("--provider", default=None, choices=["azure_openai", "gemini", "claude", "mock"])
    ap.add_argument("--no-guardrails", action="store_true")
    args = ap.parse_args()

    fa = FinAgent(provider=args.provider, guardrails_enabled=False if args.no_guardrails else None)
    session = uuid.uuid4().hex[:8]
    print(f"FinAgent ({fa.llm.provider}/{fa.llm.model}) - oturum {session}, müşteri {args.customer}. Çıkış: Ctrl+C")
    try:
        while True:
            text = input("\nSiz: ").strip()
            if not text:
                continue
            r = fa.run_turn(session, args.customer, text)
            print(f"Asistan [{(r.route or {}).get('final_intent')}]: {r.answer.answer}")
            for c in r.answer.citations:
                print(f"   ↳ {c.chunk_id} ({c.source})")
            if r.tool_calls:
                print("   araçlar:", ", ".join(f"{t['name']}→{t.get('status')}" for t in r.tool_calls))
            if r.answer.guardrail_flags:
                print("   guardrail:", ", ".join(r.answer.guardrail_flags))
            print(f"   {r.latency_ms:.0f} ms · {r.input_tokens}+{r.output_tokens} tok · ${r.cost_usd:.5f}")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        fa.close()


if __name__ == "__main__":
    main()
