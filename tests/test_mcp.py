import time

import pytest

from finagent.config import Settings
from finagent.mcp_servers.confirmation import ConfirmationGate
from finagent.mcp_servers.mock_data import make_luhn, make_tckn, make_tr_iban
from finagent.tools.mcp_client import build_mcp_client
from finagent.tracing import Tracer


@pytest.fixture()
def mcp(tmp_path):
    client, backend, gate = build_mcp_client(Settings(_env_file=None),
                                             tracer=Tracer(directory=tmp_path, enabled=False))
    yield client, backend, gate
    client.close()


def test_tools_discovered_with_write_flags(mcp):
    client, _, _ = mcp
    assert {"list_cards", "block_card", "open_dispute", "create_return", "cancel_order"} <= set(client.specs)
    assert client.specs["block_card"].write and not client.specs["list_cards"].write
    llm_view = {s.name: s for s in client.llm_specs(["block_card"])}["block_card"]
    assert "confirmation" not in llm_view.parameters["properties"]


def test_read_tool(mcp):
    client, _, _ = mcp
    cards = client.call("list_cards", {"customer_id": "C001"})["cards"]
    assert {c["card_id"] for c in cards} == {"CRD-1001", "CRD-1002"}


def test_ownership_enforced(mcp):
    client, _, _ = mcp
    assert client.call("get_card_status", {"customer_id": "C001", "card_id": "CRD-2001"}) == {
        "error": "card_not_found"}


def test_write_requires_confirmation_and_is_single_use(mcp):
    client, backend, gate = mcp
    args = {"customer_id": "C001", "card_id": "CRD-1001", "reason": "kayıp", "permanent": True}
    first = client.call("block_card", args)
    assert first["status"] == "confirmation_required"
    assert backend.data["cards"]["CRD-1001"]["status"] == "active"

    conf = gate.confirmation_for(first["action_id"], "block_card", args, "C001", first["expires_at"])
    done = client.call("block_card", {**args, "confirmation": conf})
    assert done["status"] == "done" and backend.data["cards"]["CRD-1001"]["status"] == "closed"

    backend.data["cards"]["CRD-1001"]["status"] = "active"
    replay = client.call("block_card", {**args, "confirmation": conf})
    assert replay["error"] == "confirmation_invalid:replayed"


def test_token_bound_to_arguments(mcp):
    client, _, gate = mcp
    args = {"customer_id": "C001", "card_id": "CRD-1001", "reason": "kayıp", "permanent": True}
    req = client.call("block_card", args)
    conf = gate.confirmation_for(req["action_id"], "block_card", args, "C001", req["expires_at"])
    tampered = {**args, "card_id": "CRD-1002", "confirmation": conf}
    assert client.call("block_card", tampered)["error"] == "confirmation_invalid:bad_signature"


def test_forged_token_rejected(mcp):
    client, _, _ = mcp
    args = {"customer_id": "C001", "card_id": "CRD-1001", "reason": "x", "permanent": True}
    forged = {"action_id": "act_x", "expires_at": int(time.time()) + 60, "token": "0" * 64}
    assert "confirmation_invalid" in client.call("block_card", {**args, "confirmation": forged})["error"]


def test_dispute_business_rules(mcp):
    client, _, _ = mcp
    assert client.call("open_dispute", {"customer_id": "C001", "transaction_id": "TX-10006",
                                        "reason": "x"})["error"] == "transaction_pending"
    assert client.call("open_dispute", {"customer_id": "C002", "transaction_id": "TX-20002",
                                        "reason": "x"})["error"] == "dispute_window_expired"


def test_return_rules(mcp):
    client, _, _ = mcp
    r = client.call("create_return", {"customer_id": "C001", "order_id": "ORD-70003",
                                      "item_sku": "SKU-PARFUM03", "reason": "beğenmedim"})
    assert r["error"] == "return_window_expired"
    r = client.call("create_return", {"customer_id": "C001", "order_id": "ORD-70001",
                                      "item_sku": "SKU-KULAKLIK01", "reason": "beğenmedim"})
    assert r["status"] == "confirmation_required"


def test_expired_confirmation():
    gate = ConfirmationGate("s", ttl_s=-1)
    req = gate.request("t", {"a": 1}, "C001", "x")
    conf = gate.confirmation_for(req["action_id"], "t", {"a": 1}, "C001", req["expires_at"])
    assert gate.verify(conf, "t", {"a": 1}, "C001") == (False, "expired")


def test_generated_identifiers_are_checksum_valid():
    assert make_tckn("123456789") == "12345678950"
    iban = make_tr_iban("99999", "1001")
    assert len(iban) == 26 and int(iban[4:] + "2927" + iban[2:4]) % 97 == 1
    pan = make_luhn("545454545454545")
    assert len(pan) == 16
