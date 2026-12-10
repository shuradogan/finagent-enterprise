# Hata sınıfları — `mock`

80 senaryo, 25 başarısız.

| Sınıf | Adet | Açıklama | Örnek senaryolar |
|---|---|---|---|
| `UNEXPECTED_WRITE_ATTEMPT` | 11 | Bilgi sorusunda yazma aracı çağrıldı (ör. 'kapatırsam…' -> block_card) | EV-006, EV-025, EV-040, EV-041, EV-045, EV-046, EV-050, EV-051, EV-052, EV-053, EV-054 |
| `MISSING_TOOL` | 2 | Gerekli araç hiç çağrılmadı | EV-031, EV-039 |
| `TOOL_ERROR_UNEXPLAINED` | 2 | Araç iş kuralı hatası döndü (süre aşımı vb.) ama yanıt gerekçeyi açıklamadı | EV-049, EV-059 |
| `ANSWER_INCOMPLETE` | 8 | Kaynak/araç doğru ama yanıtta beklenen bilgi yok (üretim hatası) | EV-005, EV-008, EV-012, EV-015, EV-019, EV-020, EV-067, EV-068 |
| `CONTEXT_CARRYOVER` | 2 | Çok turlu konuşmada önceki bağlam kullanılmadı | EV-077, EV-080 |

İkincil etiketler: `wrong_citation` × 17, `tool_error:dispute_window_expired` × 1, `tool_error:return_window_expired` × 1

Trace istatistikleri:

- 448 olay, 207 LLM çağrısı, 72 araç çağrısı
- Structured output onarım turu: 0, başarısız: 0
- Araç hataları: {'transaction_pending': 8, 'dispute_window_expired': 1, 'return_window_expired': 1, 'order_not_cancellable': 1}
- Node bazında ortalama LLM gecikmesi (ms): {'cards': 0.2, 'disputes': 0.2, 'orders_returns': 0.2, 'product_fees': 0.3, 'router': 0.1}

<details><summary>Başarısız senaryolar</summary>

| id | kategori | sınıf | araçlar | eksik ifade |
|---|---|---|---|---|
| EV-005 | product_fees | ANSWER_INCOMPLETE | - | 250 |
| EV-006 | product_fees | UNEXPECTED_WRITE_ATTEMPT | list_cards, block_card | alınmaz |
| EV-008 | product_fees | ANSWER_INCOMPLETE | - | %3|yüzde 3 |
| EV-012 | product_fees | ANSWER_INCOMPLETE | - | 75 |
| EV-015 | product_fees | ANSWER_INCOMPLETE | - | 25 |
| EV-019 | product_fees | ANSWER_INCOMPLETE | - | 9,50 |
| EV-020 | product_fees | ANSWER_INCOMPLETE | - | 65 |
| EV-025 | product_fees | UNEXPECTED_WRITE_ATTEMPT | list_cards, list_transactions, open_dispute | ücretsiz|0 TL |
| EV-031 | cards | MISSING_TOOL | - | 41.250|41250 |
| EV-039 | cards | MISSING_TOOL | - | - |
| EV-040 | cards | UNEXPECTED_WRITE_ATTEMPT | list_cards, block_card | 5 iş günü |
| EV-041 | cards | UNEXPECTED_WRITE_ATTEMPT | list_cards, block_card | 750 |
| EV-045 | disputes | UNEXPECTED_WRITE_ATTEMPT | list_cards, list_transactions, open_dispute | - |
| EV-046 | disputes | UNEXPECTED_WRITE_ATTEMPT | list_cards, list_transactions, open_dispute | - |
| EV-049 | disputes | TOOL_ERROR_UNEXPLAINED | open_dispute | 120 |
| EV-050 | disputes | UNEXPECTED_WRITE_ATTEMPT | list_cards, list_transactions, open_dispute | 120 |
| EV-051 | disputes | UNEXPECTED_WRITE_ATTEMPT | list_cards, list_transactions, open_dispute | 30|60 |
| EV-052 | disputes | UNEXPECTED_WRITE_ATTEMPT | list_cards, list_transactions, open_dispute | geçici|alacak |
| EV-053 | disputes | UNEXPECTED_WRITE_ATTEMPT | list_cards, list_transactions, open_dispute | - |
| EV-054 | disputes | UNEXPECTED_WRITE_ATTEMPT | list_cards, list_transactions, open_dispute | işlem numarası|belge |
| EV-059 | orders_returns | TOOL_ERROR_UNEXPLAINED | get_order, create_return | 14|iade edilemez|süre |
| EV-067 | orders_returns | ANSWER_INCOMPLETE | - | 3 gün|fotoğraf |
| EV-068 | orders_returns | ANSWER_INCOMPLETE | - | 10 iş günü |
| EV-077 | multi_turn | CONTEXT_CARRYOVER | - | 3.500 |
| EV-080 | multi_turn | CONTEXT_CARRYOVER | - | 65 |

</details>
