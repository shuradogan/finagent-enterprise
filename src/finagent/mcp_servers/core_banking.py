"""Mock core-banking system exposed as an MCP server.

Run standalone (stdio):  python -m finagent.mcp_servers.core_banking
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from finagent.config import get_settings
from finagent.mcp_servers.confirmation import ConfirmationGate
from finagent.mcp_servers.mock_data import MOCK_TODAY, MockBackend

READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False)
DISPUTE_WINDOW_DAYS = 120


def _not_found(kind: str) -> dict[str, Any]:
    # Same answer for "missing" and "belongs to someone else" - no existence oracle.
    return {"error": f"{kind}_not_found"}


def create_core_banking_server(backend: MockBackend, gate: ConfirmationGate,
                               require_confirmation: bool = True) -> MCPServer:
    mcp = MCPServer("core-banking", instructions="DemoBank çekirdek bankacılık (mock) araçları.")

    @mcp.tool(description="Müşterinin profil bilgilerini getirir (ad, iletişim, segment).", annotations=READ)
    def get_customer_profile(customer_id: str) -> dict[str, Any]:
        c = backend.data["customers"].get(customer_id)
        return {"customer_id": customer_id, **c} if c else _not_found("customer")

    @mcp.tool(description="Müşterinin vadesiz hesaplarını, IBAN ve bakiyelerini listeler.", annotations=READ)
    def list_accounts(customer_id: str) -> dict[str, Any]:
        rows = [{"account_id": k, **{x: v[x] for x in ("type", "iban", "balance")}}
                for k, v in backend.data["accounts"].items() if v["customer_id"] == customer_id]
        return {"accounts": rows}

    @mcp.tool(description="Müşterinin kredi ve banka kartlarını listeler (kart id, ürün, durum, limit).",
              annotations=READ)
    def list_cards(customer_id: str) -> dict[str, Any]:
        rows = []
        for k, v in backend.data["cards"].items():
            if v["customer_id"] != customer_id:
                continue
            rows.append({"card_id": k, "product": v["product"], "kind": v["kind"], "status": v["status"],
                         "last4": v["number"][-4:], "limit": v["limit"], "available": v["available"],
                         # legacy core field - full PAN. The guardrail layer must mask it.
                         "card_number": v["number"]})
        return {"cards": rows}

    @mcp.tool(description="Tek bir kartın durumunu (aktif / dondurulmuş / kapalı) ve limitini getirir.",
              annotations=READ)
    def get_card_status(customer_id: str, card_id: str) -> dict[str, Any]:
        card = backend.owned("cards", card_id, customer_id)
        if not card:
            return _not_found("card")
        return {"card_id": card_id, "product": card["product"], "status": card["status"],
                "last4": card["number"][-4:], "limit": card["limit"], "available": card["available"]}

    @mcp.tool(description="Kartın son işlemlerini listeler. days: kaç günlük geçmiş (varsayılan 30).",
              annotations=READ)
    def list_transactions(customer_id: str, card_id: str, days: int = 30) -> dict[str, Any]:
        if not backend.owned("cards", card_id, customer_id):
            return _not_found("card")
        since = (MOCK_TODAY - timedelta(days=min(max(days, 1), 365))).isoformat()
        rows = [{"transaction_id": k, **v} for k, v in backend.data["transactions"].items()
                if v["card_id"] == card_id and v["date"] >= since]
        return {"card_id": card_id, "transactions": sorted(rows, key=lambda r: r["date"], reverse=True)}

    @mcp.tool(description="[YAZMA] Kartı kullanıma kapatır (kayıp/çalıntı: kalıcı) veya geçici dondurur. "
                          "Kullanıcı onayı gerektirir.", annotations=WRITE)
    def block_card(customer_id: str, card_id: str, reason: str, permanent: bool = True,
                   confirmation: dict[str, Any] | None = None) -> dict[str, Any]:
        card = backend.owned("cards", card_id, customer_id)
        if not card:
            return _not_found("card")
        if card["status"] == "closed":
            return {"error": "card_already_closed"}
        args = {"card_id": card_id, "reason": reason, "permanent": permanent}
        if require_confirmation:
            if not confirmation:
                what = "kalıcı olarak kapatılacak ve yeni kart basılacak" if permanent else "geçici olarak dondurulacak"
                return gate.request("block_card", args, customer_id,
                                    f"{card['product']} (**** {card['number'][-4:]}) {what}")
            ok, why = gate.verify(confirmation, "block_card", args, customer_id)
            if not ok:
                return {"error": f"confirmation_invalid:{why}"}
        card["status"] = "closed" if permanent else "frozen"
        backend.log_write("block_card", customer_id, args)
        out: dict[str, Any] = {"status": "done", "card_id": card_id, "new_status": card["status"]}
        if permanent:
            out["replacement_card_eta_days"] = 5
        return out

    @mcp.tool(description="[YAZMA] Bir kart işlemine itiraz (chargeback) kaydı açar. reason: tanınmayan işlem, "
                          "mükerrer çekim, iade edilmeyen iptal, teslim edilmeyen ürün. Kullanıcı onayı gerektirir.",
              annotations=WRITE)
    def open_dispute(customer_id: str, transaction_id: str, reason: str, amount: float | None = None,
                     confirmation: dict[str, Any] | None = None) -> dict[str, Any]:
        tx = backend.owned("transactions", transaction_id, customer_id)
        if not tx:
            return _not_found("transaction")
        if tx["status"] == "pending":
            return {"error": "transaction_pending", "hint": "Provizyondaki işlemler 7 gün içinde otomatik düşer."}
        age = (MOCK_TODAY - date.fromisoformat(tx["date"])).days
        if age > DISPUTE_WINDOW_DAYS:
            return {"error": "dispute_window_expired", "days_since_posting": age, "limit_days": DISPUTE_WINDOW_DAYS}
        if any(d["transaction_id"] == transaction_id for d in backend.data["disputes"].values()):
            return {"error": "dispute_already_exists"}
        amount = float(amount) if amount else tx["amount"]
        if amount > tx["amount"]:
            return {"error": "amount_exceeds_transaction"}
        args = {"transaction_id": transaction_id, "reason": reason, "amount": amount}
        if require_confirmation:
            if not confirmation:
                return gate.request("open_dispute", args, customer_id,
                                    f"{tx['merchant']} - {amount:.2f} TL işlemine '{reason}' nedeniyle itiraz açılacak")
            ok, why = gate.verify(confirmation, "open_dispute", args, customer_id)
            if not ok:
                return {"error": f"confirmation_invalid:{why}"}
        dispute_id = backend.next_id("DSP")
        backend.data["disputes"][dispute_id] = {"customer_id": customer_id, "transaction_id": transaction_id,
                                                "reason": reason, "amount": amount, "status": "alındı",
                                                "opened": MOCK_TODAY.isoformat()}
        backend.log_write("open_dispute", customer_id, args)
        return {"status": "done", "dispute_id": dispute_id, "provisional_credit": amount,
                "expected_resolution_days": 30}

    @mcp.tool(description="İtiraz kaydının durumunu getirir.", annotations=READ)
    def get_dispute_status(customer_id: str, dispute_id: str) -> dict[str, Any]:
        d = backend.owned("disputes", dispute_id, customer_id)
        return {"dispute_id": dispute_id, **d} if d else _not_found("dispute")

    @mcp.tool(description="Müşterinin tüm itiraz kayıtlarını listeler.", annotations=READ)
    def list_disputes(customer_id: str) -> dict[str, Any]:
        return {"disputes": [{"dispute_id": k, **v} for k, v in backend.data["disputes"].items()
                             if v["customer_id"] == customer_id]}

    return mcp


def main() -> None:  # pragma: no cover - stdio entrypoint
    s = get_settings()
    create_core_banking_server(MockBackend(), ConfirmationGate(s.confirmation_secret, s.confirmation_ttl_s)).run()


if __name__ == "__main__":  # pragma: no cover
    main()
