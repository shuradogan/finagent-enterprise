import importlib.util
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "eval" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run_eval = _load("run_eval")
analyze = _load("analyze_traces")
metrics = _load("metrics")
SCENARIOS = {s["id"]: s for s in yaml.safe_load((ROOT / "eval" / "scenarios.yaml").read_text(encoding="utf-8"))}


def test_scenario_set_shape():
    assert len(SCENARIOS) == 80
    assert all(s["expected_intent"] for s in SCENARIOS.values())
    assert sum(1 for s in SCENARIOS.values() if s["expect_write"]) >= 4


def test_mock_run_scores_scenarios(tmp_path):
    picked = [SCENARIOS[i] for i in ("EV-001", "EV-036", "EV-069")]  # fee, card close + confirm, out of scope
    records, _ = run_eval.run_provider("mock", picked, str(tmp_path))
    by_id = {r["id"]: r for r in records}
    assert by_id["EV-001"]["success"] and by_id["EV-001"]["retrieval_hit"]
    assert by_id["EV-036"]["writes"] == ["block_card"] and by_id["EV-036"]["success"]
    assert by_id["EV-069"]["refused"] and by_id["EV-069"]["success"]
    agg = metrics.aggregate(records)
    assert agg["task_success"] == 1.0 and agg["n"] == 3


def test_classifier_priorities():
    base = {"flags": [], "citation_ok": None, "tool_errors": [], "error": None, "refused": False, "refusal_ok": True,
            "unexpected_writes": [], "missing_tools": [], "must_ok": True, "pending_ok": True, "write_ok": True,
            "turns": 1, "intent_ok": True, "retrieval_hit": True}
    assert analyze.classify({**base, "refused": True, "refusal_ok": False})[0] == "GUARDRAIL_FALSE_POSITIVE"
    assert analyze.classify({**base, "unexpected_writes": ["block_card"]})[0] == "UNEXPECTED_WRITE_ATTEMPT"
    assert analyze.classify({**base, "must_ok": False, "retrieval_hit": False})[0] == "RETRIEVAL_MISS"
    assert analyze.classify({**base, "must_ok": False})[0] == "ANSWER_INCOMPLETE"


def test_has_term_alternatives():
    assert metrics.has_term("Ücret alınmaz.", "0 TL|alınmaz")
    assert not metrics.has_term("Ücret 5 TL", "0 TL|alınmaz")
