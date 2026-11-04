# Ek ön kayıt: İngilizce set (KİLİTLİ, 4 Kasım 2026)

Tarih: 4 Kasım 2026. **Durum: kilitli.** Emre'nin onayıyla (4 Kasım, 12:01). Kilitten sonra koşu bir kez yapılır; kod bu kilit commit'indeki hâliyle geçerli.

Soru: Türkçede iki seçeneği ayıran şey bir **ek** (limana / limandan, edildi / edilmedi), İngilizcede ayrı bir **kelime** (to / from, accepted / not accepted). Soruyu bilmeden yapılan sıkıştırma ikisini farklı mı bozuyor?

Ana ön kayıt (`notlar/ana_deney_kayit.md`, kilit 46f1107) ile **her şey aynı**, yalnız dil ve samanlık farklı:

- **Model:** `Qwen/Qwen3-8B` (Türkçe ana deneyle aynı), bf16, sdpa, `enable_thinking=False`.
- **Çiftler:** Türkçe test çiftlerinin (129 çift) İngilizce karşılığı, `veri/ingilizce_ciftler_test.jsonl` (`deney/ingilizce_cift.py` üretir). Çeviri: `veri/ingilizce_ciftler.xlsx` (yapay zekâ çevirdi ve kontrol etti, Emre rastgele 20 test satırını kontrol etti) + 3 Kasım'da eklenen 6 kök çifti `veri/ingilizce_ek_kok.csv` (Claude çevirdi, Emre 4 Kasım'da onayladı). Çift kimliği, kategori, ek türü, sürüm ve grup Türkçedekiyle aynı; böylece aynı çift iki dilde karşılaştırılabilir.
- **Seçenekler:** iki İngilizce cümlenin kelime düzeyinde farklı kısmı (to / from; accepted / not accepted). Soru biçimi "cümle" (seçenekler tam cümleler), 6 harf sırası, "metinde yok" seçeneği İngilizce.
- **Samanlık:** İngilizce Vikipedi'den 48 uzun makale (`deney/ingilizce_samanlik.py`, `wikimedia/wikipedia` 20231101.en, ilk parquet, tohum 2026), liste `veri/en_belgeler.csv`. Türkçedeki her TBMM belgesi sırayla bir İngilizce belgeye eşlenir: aynı belgeyi paylaşan çiftler İngilizcede de paylaşır. Türü farklı (meclis tutanağı değil ansiklopedi); bu bir sınırlılık olarak yazılır.
- **Koşullar:** SnapKV, ExpectedAttention, Knorm, StreamingLLM (son konum), bütçeler 7168–2048, 3 konum, iğnesiz kontrol. Soru önce kontrolü yok.
- **Ön kontrol (karar kuralı, koşudan önce):** 20 satır tam önbellek. Doğru oranı < %60 ya da ortalama A+B+C kütlesi < 0,9 ise koşu yapılmaz.

## Hipotezler

1. **H-A1–H-A4 İngilizcede:** ana kayıttaki gibi, aynı kurallar (iğnesiz eleme, K3, grup başına en az 30 çift, Holm 8 test), aynı kod: `analiz/test_analiz.py`. İngilizcede "hal" grubu = to / from türü edatlar, "olumsuzluk" = not.
2. **H-E1 (dil karşılaştırması):** aynı çiftlerde `kayıp(TR) − kayıp(EN)`, hal grubunda kök grubundakinden farklı mı? Kök iki dilde de ayrı kelime olduğu için kontrol: dil ve samanlık farkından gelen genel kaymayı çıkarır (fark içinde fark). Üst bütçe (5120–7168), SnapKV ve ExpectedAttention, çift başına ortalama, iki dilde de K3'ten geçen çiftler; **iki yönlü** Mann-Whitney, Holm 2 test, şablon düzeyinde küme bootstrap %95 GA. Yön önceden tahmin edilmiyor: etki > 0 ise Türkçede ek İngilizcedeki kelimeden fazla kayboluyor, < 0 ise tersi. Gruplardan biri 30 çiftten azsa betimsel.
- **Analiz kodu:** `python analiz/ingilizce_analiz.py sonuclar/ingilizce_test.csv sonuclar/test.csv` (önce test_analiz.py'yi İngilizce veride çalıştırır, sonra H-E1). Tek fark: test_analiz.py'nin duyarlılık bölümü boş grupta çökerse atlanır (Llama ek kaydı Sapma 4).
- **Okuma:** sonuç Türkçe ve Llama sonuçlarıyla birlikte verilir. H-E1 dil ve samanlık türü birlikte değiştiği için "dil farkı" diye değil "bu iki set arasındaki fark, kökle düzeltilmiş" diye yazılır.

## Sapmalar

Yok.
