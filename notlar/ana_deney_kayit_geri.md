# Ek ön kayıt: H5 geri yükleme (KİLİTLİ, 4 Kasım 2026)

Tarih: 4 Kasım 2026. **Durum: kilitli.** Emre'nin onayıyla (4 Kasım, 14:33). Kilitten sonra koşu bir kez yapılır; kod bu kilit commit'indeki hâliyle geçerli.

Soru: sıkıştırmada kaybolan ayrım, iki seçeneği ayıran token'ların (ek, "değil" vb.) önbellekten atılmasından mı geliyor? Bu token'ları geri koyunca kayıp düzeliyor mu? Düzeliyorsa "ayırt edici token'ı koruyan sıkıştırma" fikri doğrudan desteklenir.

Ana ön kayıt (`notlar/ana_deney_kayit.md`, kilit 46f1107) ile aynı: model `Qwen/Qwen3-8B`, test çiftleri (`veri/ana_ciftler_taslak.jsonl`), aynı belgeler, 3 konum, cümle biçimi, 6 harf sırası, iğnesiz kontrol, K3, aynı ön işleme kodu (`analiz/test_analiz.py`).

- **Kapsam:** hal eki, kök, olumsuzluk (yokluk eki ve anlamca yakın hal çiftleri dışarıda: süre). SnapKV ve ExpectedAttention, bütçeler 7168–2048.
- **Koşullar** (`deney/ana.py --geri fark,rastgele,igne`), hepsi **bütçe eşit**: yöntemin tuttuğu token'lara her katman ve kafada seçilen konumlar zorla eklenir, yer açmak için tutulanlardan en düşük puanlılar çıkarılır.
  - **taban:** yöntemin kendisi (ana testle aynı).
  - **+fark:** iki sürümü ayıran token'lar. Fark bu sürümde boşsa (ör. olumlu sürümde "-me" yok) cevap kelimesinin token'ları.
  - **+rastgele (kontrol):** aynı sayıda, o kafada tutulmamış, iğne dışı rastgele konum (tohum çift, sürüm, konum ve bütçeden).
  - **+igne (üst sınır, betimsel):** iğne cümlesinin bütün token'ları.
- **Kontrol (koşudan önce, notebook):** 2 satırda +fark'ta fark (ya da kelime) tutulma oranı 1, +igne'de iğne tutulma oranı 1, kalan token sayısı tabanla aynı; taban satırları `sonuclar/test.csv`'deki aynı satırlarla aynı p_dogru. Biri tutmazsa koşu yapılmaz.

## Hipotezler (Holm 6 test, α = 0,05, tek yönlü eşli Wilcoxon, çift başına ortalama)

- **H5-1:** hal ekinde fark token'larını geri koymak ayrım kaybını azaltır: `kayıp(taban) − kayıp(+fark) > 0`, bütün bütçeler (2048–7168).
- **H5-2:** bu düzelme rastgele geri koymaktan büyüktür: `kayıp(+rastgele) − kayıp(+fark) > 0`, hal eki, bütün bütçeler.
- **H5-3:** olumsuzlukta fark token'larını geri koymak düşük bütçedeki "olumsuz"a kaymayı azaltır: `eğilim(+fark) − eğilim(taban) > 0`, alt bütçe (2048–4096; H-A3 ile aynı aralık).
- Her biri SnapKV ve ExpectedAttention için ayrı (3 × 2 = 6 test). Etki: medyan fark, şablon düzeyinde küme bootstrap %95 GA (2000, tohum 0). Karar kuralı ana kayıttaki gibi; grupta 30'dan az çift kalırsa betimsel.
- **Betimsel:** kök grubu, +igne, bütçe bazında tablolar, tutulma oranları.
- **Analiz kodu:** `python analiz/geri_analiz.py sonuclar/geri.csv` (sahte veride denendi).
- **Okuma:** H5-1 ve H5-2 doğrulanırsa kaybın önemli bir kısmı ayırt edici token'ın atılmasından gelir. H5-1 doğrulanıp +igne de düzeltmiyorsa, bilgi iğne dışında (bağlamın geri kalanında) da kayboluyor demektir.

## Sapmalar

Yok.
