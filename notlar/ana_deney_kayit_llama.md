# Ek ön kayıt: Llama-3.1-8B-Instruct ile tekrar (KİLİTLİ, 3 Kasım 2026)

Tarih: 3 Kasım 2026. **Durum: kilitli.** Emre'nin onayıyla (3 Kasım, 14:39). Kilitten sonra koşu bir kez yapılır; kod bu kilit commit'indeki hâliyle geçerli.

Ana ön kayıt (`notlar/ana_deney_kayit.md`, kilit 46f1107) ile **her şey aynı**, yalnız model farklı:

- **Model:** `meta-llama/Llama-3.1-8B-Instruct`, bf16, sdpa. Sohbet şablonu modelin kendi şablonu.
- **Veri:** aynı test çiftleri (`veri/ana_ciftler_taslak.jsonl`, test bölümü, 129 çift), aynı belgeler, 3 konum.
- **Koşullar:** SnapKV, ExpectedAttention, Knorm, StreamingLLM (son konum), bütçeler 7168–2048, 6 harf sırası, cümle biçimi, iğnesiz kontrol. Soru önce kontrolü bu ek kayıtta yok.
- **Eleme ve hipotezler:** K3 ve iğnesiz kuralı, H-A1–H-A4 (H-A3 alt bütçe), Holm 8 test, aynı analiz kodu: `python analiz/test_analiz.py sonuclar/llama_test.csv`.
- **Ön kontrol (karar kuralı, koşudan önce):** 20 test satırında tam önbellek. Doğru oranı < %60 ya da ortalama A+B+C kütlesi < 0,9 ise koşu yapılmaz (model Türkçe görevi yeterince okumuyor ya da harf okuması bozuk); bu sonuç olarak raporlanır.
- **Beklenti:** Llama'nın Türkçesi Qwen'den zayıf olabilir; K3 sonrası bir grupta 30'dan az çift kalırsa o grubun hipotezleri yalnız betimsel (ana kayıttaki kural).
- **Okuma:** sonuç Qwen'le birlikte "genelleme" olarak verilir; bir modelde doğrulanıp ötekinde doğrulanmayan hipotez "modele bağlı" diye yazılır.

## Sapmalar

1. **Model kaynağı (koşudan önce, 3 Kasım 14:45):** `meta-llama/Llama-3.1-8B-Instruct` izin gerektiriyor ve Korkut'ta izin yok (401). Aynı ağırlıkların izin istemeyen kopyası kullanılır: `NousResearch/Meta-Llama-3.1-8B-Instruct`, erişilemezse `unsloth/Llama-3.1-8B-Instruct`. Hangisinin kullanıldığı notebook çıktısında ve CSV'nin model bilgisinde. Hiçbir veri görülmeden yapıldı; başka değişiklik yok.
2. **Sıra (koşudan önce, 3 Kasım 20:05):** Emre resmi izni istedi. Notebook önce `meta-llama/Llama-3.1-8B-Instruct`'ı dener; izin gelmemişse 1. maddedeki kopyalar. Ağırlıklar aynı; hangi kaynağın kullanıldığı çıktıda yazar.
3. **Yalnız resmi model (4 Kasım):** Meta izni geldi. İlk denemede token notebook'a ulaşmadığı için notebook sessizce NousResearch kopyasına geçti; Emre bunu fark edip koşuyu yarıda kesti (o çıktılar kullanılmaz, `sonuclar/llama_*_kopya_yarim.csv` olarak kenara alınır). Kopya seçeneği (1. ve 2. madde) kaldırıldı: koşu yalnız `meta-llama/Llama-3.1-8B-Instruct` ile yapılır; token ya da izin yoksa notebook ilk hücrede durur. Analiz ve kurallar aynı; yarım koşunun sonuçlarına bakılmadı.
4. **Analiz kodu (koşudan sonra, 4 Kasım):** `test_analiz.py`'nin duyarlılık bölümü (tam ayrım ≥ 15, betimsel, Holm dışı) Llama verisinde boş grup yüzünden çöküyor (hal'de bu eşiği geçen çift yok). Bu satır atlanarak `analiz/llama_analiz_atla.py` ile çalıştırıldı; birincil testler ve öteki bölümler değişmedi. Eşiksiz K3 analizi ön kayıtlı değil, keşif olarak ayrı (`analiz/llama_kesif_esiksiz.py`).
