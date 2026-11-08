# Ek ön kayıt: Qwen3-4B ile tekrar ve H6 kuralı (KİLİTLİ, 5 Kasım 2026)

Tarih: 5 Kasım 2026. **Durum: kilitli.** Plan Emre'nin onayıyla (5 Kasım, 16:36 UTC, "ver kodları"); içerik Llama ek kaydı (`ana_deney_kayit_llama.md`) ve H6 kaydının (`ana_deney_kayit_koruma.md`) kurallarının aynısı, yeni karar yok. Kilitten sonra koşu bir kez yapılır; kod bu kilit commit'indeki hâliyle geçerli.

Neden: (1) model boyu: aynı aile, daha küçük model, 4090'a sığan boyut merdiveninin ilk basamağı (TÜBİTAK B planı); (2) H6 kuralı başka bir modelde de hal eki kaybını azaltıyor mu.

- **Model:** `Qwen/Qwen3-4B`, bf16, sdpa, `enable_thinking=False`. Tokenizer Qwen3-8B ile aynı.
- **Veri ve koşullar:** ana test ile aynı (test çiftleri, aynı belgeler, 3 konum, cümle biçimi, 6 harf sırası, iğnesiz kontrol; SnapKV, ExpectedAttention, Knorm, StreamingLLM son konum; bütçeler 7168–2048) + `--koruma ekli,ekli_fiil` (SnapKV ve ExpectedAttention). Tek koşu, çıktı `sonuclar/qwen4b_test.csv`.
- **Ön kontrol (karar kuralı, koşudan önce):** 20 test satırında tam önbellek. Doğru oranı < %60 ya da ortalama A+B+C kütlesi < 0,9 ise koşu yapılmaz; bu sonuç olarak raporlanır.
- **Hipotezler:** H-A1–H-A4 ana kayıttaki gibi (Holm 8), `python analiz/llama_analiz_atla.py sonuclar/qwen4b_test.csv` (test_analiz.py'nin aynısı, boş grupta çöken duyarlılık satırı atlanır). H6 kayıttaki gibi (Holm 2, ayrı aile): `python analiz/koruma_test_analiz.py sonuclar/qwen4b_test.csv`. K3 sonrası bir grupta 30'dan az çift kalırsa o grubun hipotezleri betimsel.
- **Betimsel:** Qwen3-8B ile aynı çiftlerde yan yana (kayıp, eğilim, H6 etkisi).
- **Süre ölçümü (T5, betimsel, ön kayıt dışı):** aynı notebook'un başında Qwen3-8B ile 10 bağlamda kural işaretleme süresi (zeyrek; soğuk ve sıcak önbellek) ve ön doldurma süresi. Çıktı `sonuclar/kural_sure.csv`.
- **Okuma:** 8B ile aynı yönde çıkarsa "boyuttan bağımsız (4B–8B)" diye; çıkmazsa "modele bağlı" diye yazılır.

## Sapmalar

1. **6 Kasım, veri üretilmeden önce:** süre ölçümü hücresinde (T5) samanlık yolu yanlıştı (`veri/ham/{belge_id}.txt`; test çiftlerinin samanlığı `veri/dogrulama/ham/`, satırın `samanlik` alanında). Hücre ilk bağlamda durdu, hiçbir sonuç dosyası yazılmadı. Yol `ana.py` ile aynı kurala getirildi (`samanlik` alanı, yoksa eski kalıp). Hipotezler, koşullar ve analiz değişmedi.
2. **6 Kasım:** süre ölçümü (T5, ön kayıt dışı) notebook'un başından sonuna taşındı, uzun koşu önce çalışsın diye (d74d7cb). Koşu bittikten sonra bu hücre, önceki analiz betiklerinin `ana` adını bir tabloyla ezmesi yüzünden çalışmadı; `import ana` ile yeniden çalıştırılacak. Koşu ve analizler etkilenmedi. 6 Kasım'da `import ana` eklenerek elle çalıştırıldı (`sonuclar/kural_sure.csv`, karar notu §26); 8 Kasım'da aynı satır notebook'un 6. hücresine de eklendi.
