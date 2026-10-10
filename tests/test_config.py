from finagent.config import Settings
from finagent.schemas import AgentAnswer, RouteDecision
from finagent.tracing import Tracer


def test_defaults_are_offline_safe():
    s = Settings(_env_file=None)
    assert s.llm_provider == "mock"
    assert s.vector_backend == "memory"
    assert s.embedding_provider == "hash"


def test_route_decision_validates_confidence():
    RouteDecision(intent="cards", confidence=0.9)
    try:
        RouteDecision(intent="cards", confidence=1.4)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("confidence > 1 must fail")


def test_answer_requires_text():
    try:
        AgentAnswer(answer="")
    except ValueError:
        return
    raise AssertionError("empty answer must fail")  # pragma: no cover


def test_tracer_writes_jsonl(tmp_path):
    t = Tracer(run_id="t1", directory=tmp_path)
    t.log("llm_call", session_id="s1", tokens=10)
    with t.span("tool_call", session_id="s1", tool="x"):
        pass
    lines = (tmp_path / "t1.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and '"latency_ms"' in lines[1]
