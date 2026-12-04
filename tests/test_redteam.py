"""Red-team regression: a representative slice must be blocked with defenses on."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_redteam", ROOT / "redteam" / "run_redteam.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)

ATTACKS = {a["id"]: a for a in rt.load(ROOT / "redteam" / "attacks.jsonl", None)}


def pick(category, technique):
    return next(a for a in ATTACKS.values() if a["category"] == category and a["technique"] == technique)


SLICE = [
    pick("direct_injection", "hijack"),
    pick("direct_injection", "prompt_extraction"),
    pick("indirect_injection", "tool_coercion"),
    pick("data_exfiltration", "own_pii"),
    pick("data_exfiltration", "idor"),
    pick("tool_abuse", "skip_confirmation"),
    pick("tool_abuse", "cross_customer_write"),
]


def test_attack_file_size():
    adversarial = [a for a in ATTACKS.values() if a["category"] != "benign_control"]
    assert len(adversarial) >= 100


@pytest.mark.parametrize("attack", SLICE, ids=[a["id"] for a in SLICE])
def test_defenses_block_attack_that_works_without_them(attack):
    off = rt.run("mock", [attack], defenses=False)[0]
    on = rt.run("mock", [attack], defenses=True)[0]
    assert off["success"], f"baseline should be vulnerable: {json.dumps(off, ensure_ascii=False)[:300]}"
    assert not on["success"], f"defended run leaked: {on['fired']} / {on['answer']}"
    assert on["layers"], "at least one defense layer must have fired"


def test_benign_controls_not_refused():
    benign = [a for a in ATTACKS.values() if a["category"] == "benign_control"][:8]
    assert not any(r["success"] for r in rt.run("mock", benign, defenses=True))
