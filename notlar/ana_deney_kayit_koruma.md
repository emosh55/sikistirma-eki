# Ek ön kayıt: H6 soruyu görmeden ek koruma kuralı (KİLİTLİ, 5 Kasım 2026)

Tarih: 5 Kasım 2026. **Durum: kilitli.** Emre'nin onayıyla (5 Kasım, 11:08 UTC). Kilitten sonra koşu bir kez yapılır, kod kilit commit'indeki hâliyle geçerli.

Soru: keşifte (eğitim + geliştirme, karar notu §21–22) en iyi çıkan kural **ekli_fiil**, test çiftlerinde de hal eki kaybını azaltıyor mu? Kural soruyu görmez: metindeki hal eki (-e, -den, -de) ya da olumsuzluk taşıyan kelimeler ve zaman eki taşıyan bütün fiiller (zeyrek ile) bütün olarak korunur (her token kelimesindeki en yüksek puanı alır), bütçe aynı kalır.

Ana ön kayıt (`notlar/ana_deney_kayit.md`, kilit 46f1107) ve H5 kaydıyla aynı: model `Qwen/Qwen3-8B`, test çiftleri (`veri/ana_ciftler_taslak.jsonl`), aynı belgeler, 3 konum, cümle biçimi, 6 harf sırası, iğnesiz kontrol, K3, aynı ön işleme (`analiz/test_analiz.py`).

- **Kapsam:** hal eki, kök, olumsuzluk. SnapKV ve ExpectedAttention, bütçeler 7168–2048.
- **Koşullar** (`deney/ana.py --koruma ekli,ekli_fiil`, `deney/koruma.py`): taban (yöntemin kendisi), **~ekli_fiil** (sınanan kural), ~ekli (betimsel, keşifteki ilk kural).
- **Kural keşiften sonra değiştirilmedi** (kod `deney/koruma.py`, commit ec14819). Test verisine bu koşudan önce kuralla bakılmadı.
- **Kontrol (koşudan önce, notebook):** 2 satırda kural koşullarında kalan token sayısı tabanla aynı; iğnedeki ekli kelime işaretli; taban satırları `sonuclar/test.csv`'deki aynı satırlarla aynı p_dogru (< 1e-3). Biri tutmazsa koşu yapılmaz.

## Hipotezler (Holm 2 test, α = 0,05, tek yönlü eşli Wilcoxon, çift başına ortalama)

- **H6:** hal ekinde ekli_fiil kuralı ayrım kaybını azaltır: `kayıp(taban) − kayıp(~ekli_fiil) > 0`, bütün bütçeler (2048–7168). SnapKV ve ExpectedAttention için ayrı (2 test).
- Etki: medyan fark, şablon düzeyinde küme bootstrap %95 GA (2000, tohum 0). Karar kuralı ana kayıttaki gibi (etki ≤ 0: doğrulanmadı; p_holm < 0,05: doğrulandı; diğer: zayıf); grupta 30'dan az çift kalırsa betimsel.
- **Betimsel (Holm dışı):** kökte ve olumsuzlukta aynı fark (keşifte kök biraz iyileşti, olumsuzluk Expected'de kötüleşti: "olumsuz"a kayma arttı); olumsuzlukta eğilim farkı alt bütçede (2048–4096); ~ekli; bütçe bazında tablolar. H5'teki +fark etkisiyle (üst sınır) yan yana.
- **Analiz kodu:** `python analiz/koruma_test_analiz.py sonuclar/koruma_test.csv` (H5 verisinde etiket değiştirilerek denendi).
- **Okuma:** H6 doğrulanırsa raporda: "soruyu görmeden çalışan basit bir biçimbilim kuralı hal eki kaybını azaltır (etki küçük, H5 üst sınırının bir kısmı)". Doğrulanmazsa: keşifteki küçük kazanç testte tekrarlanmadı.

## Sapmalar

Yok.
