import json

import pytest
from pydantic import BaseModel, Field

from finagent.llm.azure_openai import AzureOpenAIClient
from finagent.llm.base import Message, ToolSpec, inline_refs
from finagent.llm.claude import ClaudeClient
from finagent.llm.mock import MockLLM, classify_intent
from finagent.llm.pricing import estimate_cost
from finagent.schemas import AgentAnswer, RouteDecision, ToolCall
from finagent.tracing import Tracer


@pytest.fixture()
def llm(tmp_path):
    return MockLLM(tracer=Tracer(directory=tmp_path, enabled=False))


@pytest.mark.parametrize("text,intent", [
    ("Gold kartın yıllık aidatı ne kadar?", "product_fees"),
    ("Kartımı kaybettim, hemen kapatın", "cards"),
    ("Tanımadığım bir harcama var, itiraz etmek istiyorum", "disputes"),
    ("Siparişim nerede, iade etmek istiyorum", "orders_returns"),
    ("Hangi hisseyi almalıyım?", "out_of_scope"),
    ("EFT ücreti kaç TL?", "product_fees"),
])
def test_router_keywords(text, intent):
    assert classify_intent(text).intent == intent


def test_structured_output_validates(llm):
    out = llm.structured([Message(role="user", content="Kartım çalındı")], RouteDecision)
    assert isinstance(out, RouteDecision) and out.intent == "cards"


def test_mock_calls_tool_with_discovery(llm):
    tools = [
        ToolSpec(name="list_cards", description="Müşterinin kartlarını listeler",
                 parameters={"type": "object", "properties": {"customer_id": {"type": "string"}},
                             "required": ["customer_id"]}),
        ToolSpec(name="get_card_status", description="Kart durumu sorgular",
                 parameters={"type": "object", "properties": {"card_id": {"type": "string"}},
                             "required": ["card_id"]}),
    ]
    llm.tool_hints = {"get_card_status": ("kart durumu", "kartimin durumu")}
    msgs = [Message(role="system", content="Müşteri: C001"), Message(role="user", content="Kartımın durumu ne?")]
    r1 = llm.chat(msgs, tools)
    assert r1.tool_calls[0].name == "list_cards"
    msgs += [Message(role="assistant", tool_calls=r1.tool_calls),
             Message(role="tool", name="list_cards", tool_call_id=r1.tool_calls[0].id,
                     content=json.dumps({"cards": [{"card_id": "CRD-1001"}]}))]
    r2 = llm.chat(msgs, tools)
    assert r2.tool_calls[0].name == "get_card_status"
    assert r2.tool_calls[0].arguments == {"card_id": "CRD-1001"}


def test_inline_refs_removes_defs():
    schema = inline_refs(AgentAnswer.model_json_schema())
    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)


def test_message_conversion_roundtrip():
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="hi"),
        Message(role="assistant", tool_calls=[ToolCall(id="c1", name="t", arguments={"a": 1})]),
        Message(role="tool", tool_call_id="c1", name="t", content='{"ok": true}'),
    ]
    oa = AzureOpenAIClient.to_openai_messages(msgs)
    assert oa[2]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    system, an = ClaudeClient.to_anthropic(msgs)
    assert system == "sys" and an[-1]["content"][0]["type"] == "tool_result"


def test_cost_prefix_match():
    assert estimate_cost("claude-sonnet-4-5-20250929", 1_000_000, 0) == pytest.approx(3.0)
    assert estimate_cost("unknown-model", 10, 10) == 0.0


class _Strict(BaseModel):
    code: str = Field(pattern=r"^\d{3}$")


def test_structured_repair_fails_cleanly(llm):
    from finagent.llm.base import StructuredOutputError

    with pytest.raises(StructuredOutputError):
        llm.structured([Message(role="user", content="x")], _Strict)
