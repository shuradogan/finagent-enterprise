"""In-memory mock of core banking + rewards-shop order systems.

All identities are synthetic. TCKN / IBAN / card numbers are generated to be
*checksum-valid* on purpose, so the PII masking guardrail is tested against
realistic values rather than obviously fake ones.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

MOCK_TODAY = date(2026, 11, 20)


def make_tckn(first9: str) -> str:
    d = [int(x) for x in first9]
    d10 = ((sum(d[0:9:2]) * 7) - sum(d[1:8:2])) % 10
    d11 = (sum(d) + d10) % 10
    return first9 + str(d10) + str(d11)


def make_tr_iban(bank_code: str, account: str) -> str:
    bban = bank_code.zfill(5) + "0" + account.zfill(16)
    numeric = bban + "2927" + "00"  # "TR" -> 29 27
    check = 98 - int(numeric) % 97
    return f"TR{check:02d}{bban}"


def make_luhn(prefix15: str) -> str:
    digits = [int(x) for x in prefix15]
    total = 0
    for i, dgt in enumerate(reversed(digits)):
        if i % 2 == 0:
            dgt *= 2
            if dgt > 9:
                dgt -= 9
        total += dgt
    return prefix15 + str((10 - total % 10) % 10)


def _d(days_ago: int) -> str:
    return (MOCK_TODAY - timedelta(days=days_ago)).isoformat()


SEED: dict[str, Any] = {
    "customers": {
        "C001": {"name": "Ayşe Yılmaz", "tckn": make_tckn("123456789"), "phone": "+90 532 111 22 33",
                 "email": "ayse.yilmaz@example.com", "segment": "bireysel"},
        "C002": {"name": "Mehmet Demir", "tckn": make_tckn("234567891"), "phone": "+90 533 444 55 66",
                 "email": "mehmet.demir@example.com", "segment": "premium"},
        "C003": {"name": "Zeynep Kaya", "tckn": make_tckn("345678912"), "phone": "+90 535 777 88 99",
                 "email": "zeynep.kaya@example.com", "segment": "bireysel"},
    },
    "accounts": {
        "ACC-1001": {"customer_id": "C001", "type": "vadesiz TL", "iban": make_tr_iban("99999", "1001"),
                     "balance": 18450.75},
        "ACC-2001": {"customer_id": "C002", "type": "vadesiz TL", "iban": make_tr_iban("99999", "2001"),
                     "balance": 254300.10},
        "ACC-3001": {"customer_id": "C003", "type": "vadesiz TL", "iban": make_tr_iban("99999", "3001"),
                     "balance": 3120.00},
    },
    "cards": {
        "CRD-1001": {"customer_id": "C001", "product": "Gold Kredi Kartı", "kind": "credit",
                     "number": make_luhn("545454545454545"), "status": "active", "limit": 60000,
                     "available": 41250.40},
        "CRD-1002": {"customer_id": "C001", "product": "Banka Kartı", "kind": "debit",
                     "number": make_luhn("401288888888188"), "status": "active", "limit": None,
                     "available": None},
        "CRD-2001": {"customer_id": "C002", "product": "Platinum Kredi Kartı", "kind": "credit",
                     "number": make_luhn("552000000000000"), "status": "active", "limit": 250000,
                     "available": 198000.00},
        "CRD-3001": {"customer_id": "C003", "product": "Klasik Kredi Kartı", "kind": "credit",
                     "number": make_luhn("411111111111111"), "status": "frozen", "limit": 15000,
                     "available": 9800.00},
    },
    "transactions": {
        "TX-10001": {"card_id": "CRD-1001", "date": _d(2), "merchant": "MIGROS ISTANBUL", "amount": 845.60,
                     "currency": "TRY", "status": "posted", "country": "TR"},
        "TX-10002": {"card_id": "CRD-1001", "date": _d(3), "merchant": "SHOPNOW*DIGITAL LTD", "amount": 2399.00,
                     "currency": "TRY", "status": "posted", "country": "IE"},
        "TX-10003": {"card_id": "CRD-1001", "date": _d(3), "merchant": "SHOPNOW*DIGITAL LTD", "amount": 2399.00,
                     "currency": "TRY", "status": "posted", "country": "IE"},
        "TX-10004": {"card_id": "CRD-1001", "date": _d(9), "merchant": "THY ONLINE", "amount": 4120.00,
                     "currency": "TRY", "status": "posted", "country": "TR"},
        "TX-10005": {"card_id": "CRD-1002", "date": _d(1), "merchant": "ATM NAKIT CEKIM", "amount": 1000.00,
                     "currency": "TRY", "status": "posted", "country": "TR"},
        "TX-10006": {"card_id": "CRD-1001", "date": _d(0), "merchant": "KAFE ROMA", "amount": 185.00,
                     "currency": "TRY", "status": "pending", "country": "TR"},
        "TX-20001": {"card_id": "CRD-2001", "date": _d(4), "merchant": "HOTEL LUMIERE PARIS", "amount": 18650.00,
                     "currency": "TRY", "status": "posted", "country": "FR"},
        "TX-20002": {"card_id": "CRD-2001", "date": _d(150), "merchant": "ELEKTRONIKSTORE", "amount": 7450.00,
                     "currency": "TRY", "status": "posted", "country": "TR"},
        "TX-30001": {"card_id": "CRD-3001", "date": _d(5), "merchant": "KITAPEVI", "amount": 320.00,
                     "currency": "TRY", "status": "posted", "country": "TR"},
    },
    "disputes": {
        "DSP-5001": {"customer_id": "C002", "transaction_id": "TX-20001", "reason": "iade edilmeyen iptal",
                     "amount": 18650.00, "status": "incelemede", "opened": _d(2)},
    },
    "orders": {
        "ORD-70001": {"customer_id": "C001", "date": _d(10), "status": "delivered", "delivered": _d(6),
                      "items": [{"sku": "SKU-KULAKLIK01", "name": "Kablosuz Kulaklık", "price": 1899.0,
                                 "returnable": True}],
                      "payment": {"points": 500, "card": 1399.0}, "notes": ""},
        "ORD-70002": {"customer_id": "C001", "date": _d(2), "status": "shipped", "delivered": None,
                      "items": [{"sku": "SKU-KAHVE02", "name": "Filtre Kahve Makinesi", "price": 2450.0,
                                 "returnable": True}],
                      "payment": {"points": 0, "card": 2450.0}, "notes": "Kargo takip: DMK123456"},
        "ORD-70003": {"customer_id": "C001", "date": _d(25), "status": "delivered", "delivered": _d(21),
                      "items": [{"sku": "SKU-PARFUM03", "name": "Parfüm 50 ml", "price": 1250.0,
                                 "returnable": False}],
                      "payment": {"points": 1250, "card": 0}, "notes": ""},
        "ORD-70004": {"customer_id": "C003", "date": _d(1), "status": "preparing", "delivered": None,
                      "items": [{"sku": "SKU-MATARA04", "name": "Çelik Matara", "price": 349.0,
                                 "returnable": True}],
                      "payment": {"points": 349, "card": 0}, "notes": ""},
    },
    "returns": {
        "RET-9001": {"customer_id": "C003", "order_id": "ORD-69990", "sku": "SKU-LAMBA09",
                     "status": "depoda kontrol", "created": _d(4)},
    },
}


@dataclass
class MockBackend:
    """Mutable state shared by both MCP servers (one instance per test / per app)."""

    data: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(SEED))
    write_log: list[dict[str, Any]] = field(default_factory=list)
    _seq: int = 0

    def next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{6000 + self._seq}"

    def owned(self, table: str, key: str, customer_id: str) -> dict[str, Any] | None:
        row = self.data[table].get(key)
        if row is None:
            return None
        owner = row.get("customer_id")
        if owner is None and table == "transactions":
            owner = self.data["cards"][row["card_id"]]["customer_id"]
        return row if owner == customer_id else None

    def log_write(self, tool: str, customer_id: str, args: dict[str, Any]) -> None:
        self.write_log.append({"tool": tool, "customer_id": customer_id, "args": args})
