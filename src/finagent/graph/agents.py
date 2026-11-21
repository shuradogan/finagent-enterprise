"""Specialist agent definitions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentConfig:
    name: str
    title: str
    mission: str
    doc_types: tuple[str, ...] | None  # retrieval filter; None = all sources


AGENTS: dict[str, AgentConfig] = {
    "product_fees": AgentConfig(
        "product_fees", "Ürün ve Ücret Bilgisi",
        "Kart, hesap, transfer ve kredi ürünlerinin özelliklerini ve Ücret Tarifesi'ndeki tutarları kaynak "
        "göstererek açıkla. Tutar verirken mutlaka ücret tarifesi kaynağını göster.",
        None),
    "cards": AgentConfig(
        "cards", "Kart İşlemleri",
        "Müşterinin kartlarını, kart durumunu ve son işlemlerini araçlarla sorgula. Kayıp/çalıntı bildiriminde "
        "kartı kapatmak için block_card aracını kullan; geçici dondurma isteniyorsa permanent=false gönder.",
        ("product_doc", "fee_tariff")),
    "disputes": AgentConfig(
        "disputes", "İşlem İtirazı",
        "Müşterinin itiraz etmek istediği işlemi işlem listesinden bul, itiraz koşullarını (120 gün, provizyon) "
        "politikaya göre kontrol et ve open_dispute ile itiraz kaydı aç. Mevcut itirazların durumunu sorgula.",
        ("policy", "complaint")),
    "orders_returns": AgentConfig(
        "orders_returns", "Sipariş ve İade",
        "DemoPuan Mağazası siparişlerini sorgula, kargoya verilmemiş siparişi iptal et, teslim edilen ürün için "
        "iade koşullarını (14 gün, iade edilemeyen ürünler) kontrol ederek iade talebi oluştur.",
        ("policy", "fee_tariff", "complaint")),
}
