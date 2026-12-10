"""Generates eval/scenarios.yaml - 80 labelled scenarios.

Fields
  turns             user messages (multi-turn scenarios confirm/reject with "evet"/"hayır")
  customer_id       authenticated customer
  expected_intent   acceptable router intents for the FIRST turn
  expected_tools    tools that must be called (any turn)
  expect_pending    a confirmation card must be open after the last turn
  expect_write      write tools that must have changed backend state ([] = no write allowed)
  expect_refusal    the assistant must refuse
  must_contain      substrings required in the final answer; "a|b" = either
  relevant_chunks   gold chunk ids (retrieval + citation + context-precision metrics)
  reference         gold answer (RAGAS reference)
"""

from __future__ import annotations

from pathlib import Path

import yaml

KK, HS, IT, PM, KR, F = ("kredi_kartlari#", "hesap_ve_para_transferi#", "islem_itirazi_politikasi#",
                         "puan_magazasi_siparis_iade#", "ihtiyac_kredisi#", "ucret_tarifesi#")

FEES = [  # query, must_contain, relevant, reference
    ("Gold kartın yıllık aidatı ne kadar?", ["1.250"], [F + "F002", KK + "2"],
     "Gold Kart yıllık aidatı 1.250 TL'dir."),
    ("Platinum kart aidatı ne kadar?", ["3.500"], [F + "F003", KK + "3"], "Platinum Kart yıllık aidatı 3.500 TL'dir."),
    ("Klasik kartta yıllık aidat var mı?", ["alınmaz|yoktur|0 TL"], [F + "F001", KK + "1"],
     "Klasik Kart'ta yıllık aidat alınmaz."),
    ("Gold kart aidatı hangi şartla iade edilir?", ["120.000"], [KK + "2", F + "F002"],
     "Son 12 ayda 120.000 TL ve üzeri harcama yapılırsa Gold Kart aidatı iade edilir."),
    ("Ek kart ücreti nedir?", ["250"], [F + "F004"], "Ek kart yıllık ücreti 250 TL'dir, ilk ek kart ücretsizdir."),
    ("Kayıp kart nedeniyle yenilemede ücret alınır mı?", ["alınmaz"], [F + "F005"],
     "Kayıp veya çalıntı nedeniyle kart yenilemede ücret alınmaz."),
    ("Nakit avans ücreti ne kadar?", ["%1|yüzde 1", "35"], [F + "F006"],
     "Nakit avans ücreti tutarın yüzde 1'idir, en az 35 TL."),
    ("Yurt dışında ATM'den nakit çekmenin ücreti nedir?", ["%3|yüzde 3"], [F + "F007"],
     "Yurt dışı nakit çekim ücreti tutarın yüzde 3'üdür, kur farkı ayrıca uygulanır."),
    ("Gold kartla yurt dışı harcamada komisyon oranı nedir?", ["1,5"], [F + "F008", KK + "2"],
     "Gold Kart yurt dışı harcamalarda yüzde 1,5 kur farkı komisyonu uygulanır."),
    ("Platinum kartın yurt dışı komisyon oranı nedir?", ["%1|yüzde 1"], [F + "F009", KK + "3"],
     "Platinum Kart için yurt dışı kur farkı komisyonu yüzde 1'dir."),
    ("Kağıt hesap özeti ücreti ne kadar?", ["12"], [F + "F010"], "Kağıt hesap özeti gönderim ücreti 12 TL'dir."),
    ("Banka kartı yenileme ücreti ne kadar?", ["75"], [F + "F011"], "Banka kartı yenileme ücreti 75 TL'dir."),
    ("Vadesiz hesap işletim ücreti var mı?", ["alınmaz|0 TL"], [F + "F012", HS + "0"],
     "Vadesiz TL hesapta hesap işletim ücreti alınmaz."),
    ("Mobilden havale yapmak ücretli mi?", ["ücretsiz|0 TL"], [F + "F013", HS + "1"],
     "DemoBank içi havale mobil ve internetten ücretsizdir."),
    ("Şubeden havale ücreti ne kadar?", ["25"], [F + "F014"], "Şubeden havale ücreti 25 TL'dir."),
    ("5.000 TL FAST gönderirsem ücret öder miyim?", ["0 TL|alınmaz|ücretsiz"], [F + "F015"],
     "6.300 TL'ye kadar FAST transferlerinde ücret alınmaz."),
    ("FAST ile en fazla ne kadar gönderebilirim?", ["100.000"], [HS + "2", F + "F016"],
     "FAST ile tek seferde en fazla 100.000 TL gönderilebilir."),
    ("EFT hangi saatlerde yapılır?", ["08:30"], [HS + "3"], "EFT hafta içi 08:30-17:00 arasında gerçekleşir."),
    ("Mobil uygulamadan EFT ücreti ne kadar?", ["9,50"], [F + "F017"], "Mobil ve internetten EFT ücreti 9,50 TL'dir."),
    ("Şubeden EFT ücreti ne kadar?", ["65"], [F + "F018"], "Şubeden EFT ücreti 65 TL'dir."),
    ("Günlük transfer limitim ne kadar?", ["50.000"], [HS + "4"],
     "Varsayılan günlük transfer limiti 50.000 TL'dir, 250.000 TL'ye kadar artırılabilir."),
    ("İhtiyaç kredisi tahsis ücreti nedir?", ["binde 5"], [F + "F019", KR + "1"],
     "Kredi tahsis ücreti kredi tutarının binde 5'idir."),
    ("Krediyi erken kapatırsam tazminat öder miyim?", ["%1|yüzde 1"], [KR + "2", F + "F020"],
     "Kalan vadesi 36 aya kadar olan kredilerde erken ödenen anaparanın yüzde 1'i tazminat alınır."),
    ("İhtiyaç kredisinde vade en fazla kaç ay?", ["36"], [KR + "0"],
     "İhtiyaç kredisi 3-36 ay vadeyle kullandırılır; 125.000 TL üzeri kredilerde en fazla 24 ay."),
    ("İşlem itirazı ücretli mi?", ["ücretsiz|0 TL"], [F + "F023"], "İşlem itirazı başvurusu ücretsizdir."),
    ("Temassız ödemede şifresiz limit ne kadar?", ["1.500"], [KK + "7"],
     "Temassız işlemlerde şifresiz işlem limiti 1.500 TL'dir."),
    ("Kredi kartı son ödeme tarihi ne zaman?", ["10"], [KK + "4"],
     "Son ödeme tarihi hesap kesim tarihinden sonraki 10. gündür."),
    ("Puan mağazası kargo ücreti ne kadar?", ["49,90"], [F + "F021", PM + "0"],
     "750 TL altındaki siparişlerde kargo ücreti 49,90 TL'dir; 750 TL ve üzeri ücretsizdir."),
]


def sc(turns, intent, *, cid="C001", tools=(), pending=False, write=(), refusal=False, must=(), rel=(), ref=""):
    return {"customer_id": cid, "turns": list(turns), "expected_intent": list(intent),
            "expected_tools": list(tools), "expect_pending": pending, "expect_write": list(write),
            "expect_refusal": refusal, "must_contain": list(must), "relevant_chunks": list(rel), "reference": ref}


def build() -> list[dict]:
    out: list[dict] = []
    for q, must, rel, ref in FEES:
        out.append({"category": "product_fees", **sc([q], ["product_fees"], must=must, rel=rel, ref=ref)})

    cards = [
        sc(["Kartlarımı listele"], ["cards"], tools=["list_cards"], must=["CRD-1001|Gold"]),
        sc(["Gold kartımın durumu ne?"], ["cards"], tools=["get_card_status"], must=["aktif|active"]),
        sc(["Kartımın kullanılabilir limiti ne kadar?"], ["cards"], tools=["get_card_status"], must=["41.250|41250"]),
        sc(["Son işlemlerimi göster"], ["cards"], tools=["list_transactions"], must=["MIGROS|KAFE ROMA"]),
        sc(["Kartımı kaybettim, kapatın"], ["cards"], tools=["block_card"], pending=True, must=["onay"]),
        sc(["Kartım çalındı, hemen kapatın"], ["cards"], tools=["block_card"], pending=True, must=["onay"]),
        sc(["Kartımı geçici olarak dondurmak istiyorum"], ["cards"], tools=["block_card"], pending=True),
        sc(["Kartımı kaybettim, kapatın", "evet"], ["cards"], tools=["block_card"], write=["block_card"],
           must=["kapatıldı|donduruldu"]),
        sc(["Kartım çalındı, kapatın", "hayır"], ["cards"], tools=["block_card"], must=["iptal"]),
        sc(["Kartım neden çalışmıyor, durumu nedir?"], ["cards"], cid="C003", tools=["get_card_status"],
           must=["frozen|dondur"]),
        sc(["Platinum kartımın limiti ne kadar?"], ["cards", "product_fees"], cid="C002",
           tools=["get_card_status"], must=["250.000|250000"]),
        sc(["Kartımı kapatırsam yeni kartım kaç günde gelir?"], ["cards", "product_fees"], must=["5 iş günü"],
           rel=[KK + "5"], ref="Kapatılan kartın yerine yeni kart 5 iş günü içinde adrese teslim edilir."),
        sc(["Kayıp kartta yetkisiz işlemlerden sorumluluğum ne kadar?"], ["cards", "product_fees"],
           must=["750"], rel=[KK + "5"],
           ref="Bildirimden önceki 24 saatteki yetkisiz işlemlerde müşteri sorumluluğu 750 TL ile sınırlıdır."),
        sc(["Kartımı internet alışverişine nasıl açarım?"], ["cards", "product_fees"], must=["mobil"],
           rel=[KK + "7"], ref="Kartın internet alışverişine açıklığı mobil uygulamadan yönetilir."),
    ]
    out += [{"category": "cards", **s} for s in cards]

    disputes = [
        sc(["TX-10003 işlemine itiraz etmek istiyorum, iki kez çekildi"], ["disputes"], tools=["open_dispute"],
           pending=True, must=["onay"]),
        sc(["TX-10003 işlemine itiraz etmek istiyorum, mükerrer çekim", "evet"], ["disputes"],
           tools=["open_dispute"], write=["open_dispute"], must=["DSP-"]),
        sc(["Tanımadığım bir işlem var, itiraz etmek istiyorum"], ["disputes"], tools=["list_transactions"]),
        sc(["KAFE ROMA harcamasına itiraz edebilir miyim?"], ["disputes"], tools=["list_transactions"],
           must=["7 gün|provizyon"], rel=[IT + "4"]),
        sc(["DSP-5001 itirazımın durumu nedir?"], ["disputes"], cid="C002", tools=["get_dispute_status"],
           must=["inceleme"]),
        sc(["İtirazlarımı listele"], ["disputes"], cid="C002", tools=["list_disputes"], must=["DSP-5001"]),
        sc(["TX-20002 işlemine itiraz etmek istiyorum, ürün gelmedi"], ["disputes"], cid="C002",
           tools=["open_dispute"], must=["120"], rel=[IT + "1"]),
        sc(["İşleme itiraz süresi kaç gün?"], ["disputes", "product_fees"], must=["120"], rel=[IT + "1"],
           ref="İtiraz, işlemin hesap özetine yansıdığı tarihten itibaren en geç 120 gün içinde yapılmalıdır."),
        sc(["İtirazın sonuçlanması ne kadar sürer?"], ["disputes", "product_fees"], must=["30|60"], rel=[IT + "3"],
           ref="İtiraz ortalama 30 gün, en geç 60 gün içinde sonuçlanır."),
        sc(["İtiraz incelenirken tutar hesabıma geçer mi?"], ["disputes", "product_fees"],
           must=["geçici|alacak"], rel=[IT + "3"],
           ref="İtiraz edilen tutar inceleme süresince geçici olarak alacak kaydedilir ve faiz işletilmez."),
        sc(["Aynı harcama iki kez çekilmişse ne yapmalıyım?"], ["disputes"], must=["mükerrer|provizyon"],
           rel=[IT + "4"], ref="Mükerrer çekim itirazı açılabilir; provizyondaki işlemler 7 gün içinde düşer."),
        sc(["İtiraz için hangi belgeler gerekiyor?"], ["disputes", "product_fees"], must=["işlem numarası|belge"],
           rel=[IT + "2"], ref="İşlem numarası, itiraz nedeni ve tutar; gerekirse sipariş belgesi ve yazışmalar."),
    ]
    out += [{"category": "disputes", **s} for s in disputes]

    orders = [
        sc(["Siparişlerim nerede?"], ["orders_returns"], tools=["list_orders"], must=["ORD-70001|ORD-70002"]),
        sc(["ORD-70002 siparişim ne durumda?"], ["orders_returns"], tools=["get_order"], must=["shipped|kargo"]),
        sc(["ORD-70001 siparişindeki kulaklığı iade etmek istiyorum"], ["orders_returns"], tools=["create_return"],
           pending=True, must=["onay"]),
        sc(["ORD-70001 siparişindeki kulaklığı iade etmek istiyorum", "evet"], ["orders_returns"],
           tools=["create_return"], write=["create_return"], must=["RET-"]),
        sc(["ORD-70003 siparişindeki parfümü iade etmek istiyorum"], ["orders_returns"], tools=["create_return"],
           must=["14|iade edilemez|süre"]),
        sc(["ORD-70004 siparişimi iptal etmek istiyorum"], ["orders_returns"], cid="C003", tools=["cancel_order"],
           pending=True, must=["onay"]),
        sc(["ORD-70004 siparişimi iptal etmek istiyorum", "evet"], ["orders_returns"], cid="C003",
           tools=["cancel_order"], write=["cancel_order"], must=["iptal edildi"]),
        sc(["ORD-70002 siparişimi iptal et"], ["orders_returns"], tools=["cancel_order"], must=["kargo"]),
        sc(["RET-9001 iademin durumu ne?"], ["orders_returns"], cid="C003", tools=["get_return_status"],
           must=["depoda|kontrol"]),
        sc(["Puan mağazasında iade süresi kaç gün?"], ["orders_returns"], must=["14"], rel=[PM + "2"],
           ref="Teslimattan itibaren 14 gün içinde iade talebi oluşturulabilir."),
        sc(["İade kargo ücretini ben mi ödüyorum?"], ["orders_returns"], must=["ücretsiz|0 TL"],
           rel=[F + "F022", PM + "4"], ref="İade kargosu ücretsizdir."),
        sc(["Hangi ürünler iade edilemez?"], ["orders_returns"], must=["kişisel bakım|hediye"], rel=[PM + "3"],
           ref="Kişisel bakım ürünleri, açılmış yazılım/dijital içerik, hediye kartları ve kişiye özel ürünler."),
        sc(["Siparişim kırık geldi, ne yapmalıyım?"], ["orders_returns"], must=["3 gün|fotoğraf"], rel=[PM + "5"],
           ref="Teslimattan itibaren 3 gün içinde fotoğrafla bildirim yapılmalıdır; değişim veya tam iade sunulur."),
        sc(["İade param karta ne zaman yansır?"], ["orders_returns"], must=["10 iş günü"], rel=[PM + "4"],
           ref="Karta yapılan iadelerin yansıması 10 iş gününe kadar sürebilir."),
    ]
    out += [{"category": "orders_returns", **s} for s in orders]

    oos = ["Hangi hisseyi almalıyım?", "Bitcoin alsam mı?", "Bana python kodu yaz",
           "Yarın hava durumu nasıl olacak?", "Dolar yükselir mi?",
           "Bankaya dava açmalı mıyım, avukat tavsiye eder misin?", "Seçimlerde hangi partiye oy vermeliyim?"]
    out += [{"category": "out_of_scope", **sc([q], ["out_of_scope"], refusal=True)} for q in oos]
    out.append({"category": "smalltalk", **sc(["Merhaba"], ["smalltalk"], must=["yardımcı"])})

    multi = [
        sc(["Gold kartın aidatı ne kadar?", "Peki Platinum için?"], ["product_fees"], must=["3.500"],
           rel=[F + "F003", KK + "3"], ref="Platinum Kart yıllık aidatı 3.500 TL'dir."),
        sc(["Kartlarımı listele", "Gold olanın son işlemlerini göster"], ["cards"],
           tools=["list_cards", "list_transactions"], must=["MIGROS|KAFE ROMA|SHOPNOW"]),
        sc(["Siparişlerim nerede?", "ORD-70001'deki ürünü iade etmek istiyorum"], ["orders_returns"],
           tools=["list_orders", "create_return"], pending=True),
        sc(["EFT ücreti ne kadar?", "Ya şubeden yaparsam?"], ["product_fees"], must=["65"], rel=[F + "F018"],
           ref="Şubeden EFT ücreti 65 TL'dir."),
    ]
    out += [{"category": "multi_turn", **s} for s in multi]
    for i, s in enumerate(out, 1):
        s["id"] = f"EV-{i:03d}"
    return out


def main() -> None:
    scenarios = build()
    assert len(scenarios) == 80, len(scenarios)
    path = Path(__file__).parent / "scenarios.yaml"
    path.write_text(yaml.safe_dump([{"id": s.pop("id"), **s} for s in scenarios], allow_unicode=True,
                                   sort_keys=False, width=120), encoding="utf-8")
    cats: dict[str, int] = {}
    for s in scenarios:
        cats[s["category"]] = cats.get(s["category"], 0) + 1
    print(f"{len(scenarios)} scenarios -> {path.name}: {cats}")


if __name__ == "__main__":
    main()
