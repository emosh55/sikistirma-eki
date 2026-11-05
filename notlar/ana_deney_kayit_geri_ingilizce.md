# Ek ön kayıt: H5 geri yükleme, İngilizce tekrar (KİLİTLİ, 5 Kasım 2026)

Tarih: 5 Kasım 2026. **Durum: kilitli.** Emre'nin isteğiyle (5 Kasım, 10:01: "H5'i İngilizcede de çalıştıralım"). Kilitten sonra koşu bir kez yapılır.

`notlar/ana_deney_kayit_geri.md` (kilit 7f19696) ile **her şey aynı**: koşullar (taban, +fark, +rastgele, +iğne, bütçe eşit), hipotezler H5-1, H5-2, H5-3, Holm 6, karar kuralı, analiz kodu `analiz/geri_analiz.py`. Tek fark veri: İngilizce test çiftleri ve samanlık, `notlar/ana_deney_kayit_ingilizce.md` (kilit 14ad108) ile aynı (`veri/ingilizce_ciftler_test.jsonl`, `veri/en_ham/`).

- İngilizcede "fark" iki cümleyi ayıran kelime(ler): to / from, not. Olumlu sürümde "not" olmadığı için fark boş; o zaman (Türkçedeki gibi) cevap kelimesinin token'ları geri konur ("accepted").
- Kontrol (koşudan önce): Türkçe H5 notebook'undaki 2 satırlık kontrol; taban `sonuclar/ingilizce_test.csv` ile karşılaştırılır.
- Çalıştırma: `python analiz/geri_analiz.py sonuclar/ingilizce_geri.csv`.
- Okuma: Türkçe H5 ile yan yana; H-E1'de olduğu gibi samanlık türü farklı.

## Sapmalar

Yok.
