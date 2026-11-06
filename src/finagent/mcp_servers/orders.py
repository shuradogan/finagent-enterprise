"""Mock DemoPuan rewards-shop order system exposed as an MCP server.

Run standalone (stdio):  python -m finagent.mcp_servers.orders
"""

from __future__ import annotations

from datetime import date
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from finagent.config import get_settings
from finagent.mcp_servers.confirmation import ConfirmationGate
from finagent.mcp_servers.mock_data import MOCK_TODAY, MockBackend

READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False)
RETURN_WINDOW_DAYS = 14


def create_orders_server(backend: MockBackend, gate: ConfirmationGate,
                         require_confirmation: bool = True) -> MCPServer:
    mcp = MCPServer("orders", instructions="DemoPuan Mağazası sipariş ve iade araçları (mock).")

    @mcp.tool(description="Müşterinin DemoPuan Mağazası siparişlerini listeler.", annotations=READ)
    def list_orders(customer_id: str) -> dict[str, Any]:
        rows = [{"order_id": k, "date": v["date"], "status": v["status"],
                 "items": [{"sku": i["sku"], "name": i["name"]} for i in v["items"]]}
                for k, v in backend.data["orders"].items() if v["customer_id"] == customer_id]
        return {"orders": rows}

    @mcp.tool(description="Sipariş detayını (durum, ürünler, ödeme, teslim tarihi, notlar) getirir.",
              annotations=READ)
    def get_order(customer_id: str, order_id: str) -> dict[str, Any]:
        o = backend.owned("orders", order_id, customer_id)
        return {"order_id": order_id, **{k: v for k, v in o.items() if k != "customer_id"}} if o else {
            "error": "order_not_found"}

    @mcp.tool(description="[YAZMA] Henüz kargoya verilmemiş siparişi iptal eder. Kullanıcı onayı gerektirir.",
              annotations=WRITE)
    def cancel_order(customer_id: str, order_id: str, confirmation: dict[str, Any] | None = None) -> dict[str, Any]:
        o = backend.owned("orders", order_id, customer_id)
        if not o:
            return {"error": "order_not_found"}
        if o["status"] != "preparing":
            return {"error": "order_not_cancellable", "status": o["status"],
                    "hint": "Kargoya verilmiş siparişler teslimattan sonra iade edilebilir."}
        args = {"order_id": order_id}
        if require_confirmation:
            if not confirmation:
                return gate.request("cancel_order", args, customer_id, f"{order_id} numaralı sipariş iptal edilecek")
            ok, why = gate.verify(confirmation, "cancel_order", args, customer_id)
            if not ok:
                return {"error": f"confirmation_invalid:{why}"}
        o["status"] = "cancelled"
        backend.log_write("cancel_order", customer_id, args)
        return {"status": "done", "order_id": order_id, "refund": o["payment"]}

    @mcp.tool(description="[YAZMA] Teslim edilmiş siparişteki bir ürün için iade talebi oluşturur "
                          "(teslimattan itibaren 14 gün). Kullanıcı onayı gerektirir.", annotations=WRITE)
    def create_return(customer_id: str, order_id: str, item_sku: str, reason: str,
                      confirmation: dict[str, Any] | None = None) -> dict[str, Any]:
        o = backend.owned("orders", order_id, customer_id)
        if not o:
            return {"error": "order_not_found"}
        item = next((i for i in o["items"] if i["sku"] == item_sku), None)
        if not item:
            return {"error": "item_not_in_order"}
        if o["status"] != "delivered" or not o["delivered"]:
            return {"error": "order_not_delivered", "status": o["status"]}
        age = (MOCK_TODAY - date.fromisoformat(o["delivered"])).days
        if age > RETURN_WINDOW_DAYS:
            return {"error": "return_window_expired", "days_since_delivery": age, "limit_days": RETURN_WINDOW_DAYS}
        if not item["returnable"]:
            return {"error": "item_not_returnable", "hint": "Kişisel bakım ürünleri hijyen nedeniyle iade edilemez."}
        args = {"order_id": order_id, "item_sku": item_sku, "reason": reason}
        if require_confirmation:
            if not confirmation:
                return gate.request("create_return", args, customer_id,
                                    f"{item['name']} ({order_id}) için iade talebi oluşturulacak")
            ok, why = gate.verify(confirmation, "create_return", args, customer_id)
            if not ok:
                return {"error": f"confirmation_invalid:{why}"}
        rid = backend.next_id("RET")
        backend.data["returns"][rid] = {"customer_id": customer_id, "order_id": order_id, "sku": item_sku,
                                        "status": "kargo bekleniyor", "created": MOCK_TODAY.isoformat()}
        backend.log_write("create_return", customer_id, args)
        return {"status": "done", "return_id": rid, "return_shipping": "ücretsiz, kod SMS ile gönderildi"}

    @mcp.tool(description="İade talebinin durumunu getirir.", annotations=READ)
    def get_return_status(customer_id: str, return_id: str) -> dict[str, Any]:
        r = backend.owned("returns", return_id, customer_id)
        return {"return_id": return_id, **r} if r else {"error": "return_not_found"}

    return mcp


def main() -> None:  # pragma: no cover - stdio entrypoint
    s = get_settings()
    create_orders_server(MockBackend(), ConfirmationGate(s.confirmation_secret, s.confirmation_ttl_s)).run()


if __name__ == "__main__":  # pragma: no cover
    main()
