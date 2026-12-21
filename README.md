# Sıkıştırma Eki Siler mi?

**Türkçede KV Önbellek Hatalarının Veri Madenciliğiyle Analizi** · Veri Madenciliği dersi projesi · Mert Kayadelen, Muhammed Emre Gökdemir · Danışman: Dr. Öğr. Üyesi Kerem Gencer · Ekim–Aralık 2026

Büyük dil modelleri uzun bir metni okurken her token için bir "anahtar–değer" (KV) kaydı tutar. Bellek yetmeyince bu önbellek sıkıştırılır, yani kayıtların bir kısmı atılır. Bu projede, Türkçede anlamı değiştiren küçük parçaların (hal eki, olumsuzluk: "merkez**e** / merkez**den**", "öden**di** / öden**medi**") bu sıkıştırmada kaybolup kaybolmadığını inceledik. Ana veri seti 102 TBMM tutanağından çıkarılan 816 bin token'lık bir kayıt: her token için üç sıkıştırma yönteminin onu tutup tutmadığı ve token'ın biçimbilim özellikleri. Bu kayıt üzerinde sınıflandırma, birliktelik kuralları, aykırı değer analizi ve kümeleme yaptık. Bulguların cevaba etkisini, tek ekle ayrılan cümle çiftlerini uzun metinlere gizleyip sıkıştırmadan sonra soru sorarak ölçtük (ana model Qwen3-8B).

> **Durum (21 Aralık 2026):** Proje tamamlandı; deneyler, analizler, rapor ve sunum bitti.

---

## Ana bulgular

| Bulgu | Sayı | Nerede |
| --- | --- | --- |
| Token'ın atılmasını çoğunlukla konumu belirliyor | Yalnız konumla AUC 0,85 (SnapKV), doğrulama belgelerinde | `analiz/madencilik.ipynb`, `sonuclar/madencilik/` |
| Biçimbilimin katkısı küçük ama yeni belgelerde de var | AUC kazancı SnapKV +0,001, ExpectedAttention +0,007, Knorm +0,010 (GA sıfırın üstünde) | aynı |
| -den eki -e ekinden, olumsuzluk eki ortalamadan sık atılıyor | Ek token'ının atılma oranı SnapKV 0,64 / 0,53, ExpectedAttention 0,66 / 0,50; ön kayıtlı token testleri H-T1–H-T5 doğrulandı | aynı, `sonuclar/token_dogrulama_duzeltilmis.txt` |
| Keşifte bulunan kurallar yeni belgelerde de tutuyor | Kuralların hepsi doğrulamada kaldıraç > 1 (Spearman 0,91 / 0,97) | aynı |
| Sıkıştırma altında olumlu cümle olumsuzundan daha kırılgan | Ön kayıtlı H-A3 iki yöntemde doğrulandı; iki dilde ve üç modelde aynı yön | `sonuclar/test_analiz_cikti.txt` |
| Hal eki kökten fazla bozuluyor, yalnız ExpectedAttention'da | Ön kayıtlı ölçüde 0,135 (p_Holm < 0,001); yuvarlanmamış ölçüde 0,10; SnapKV'de fark yok | `sonuclar/test_analiz_cikti.txt`, `sonuclar/tavan_ham_cikti.txt` |
| Kayıp, ayırt edici token'ların atılmasından geliyor | Onları geri koymak hal kaybının SnapKV'de yaklaşık yarısını, ExpectedAttention'da üçte birinden fazlasını kurtarıyor; rastgele token koymak etkisiz | `sonuclar/geri_analiz_cikti.txt` |
| Soruyu görmeyen ek koruma kuralı hal kaybını azaltıyor | SnapKV 0,035, ExpectedAttention 0,134; rastgele korumadan iyi; gerçek TBMM cümlelerinde etki küçülüyor (0,019 / 0,045) | `sonuclar/koruma_yamali_*.txt`, `sonuclar/dogal_koruma_cikti_dogal.txt` |

Olumsuzluk etiketi: zeyrek eşit çözümlemelerde olumsuzluksuz, isim-fiilli olanı seçer (ödeme, açılma olumsuz sayılmaz); üç tutanakta elle denetlendi, 101 işaretten 100'ü doğru. Doğrulama belgelerinin sıklık özellikleri keşif belgelerinden sayılır. Aykırı belge ve keşif–test ortak cümle duyarlılıkları sonucu değiştirmiyor. Ayrıntı: notlar/ana_altyapi.md §35.

**Söyleyemediklerimiz:** SnapKV'de hal ekinin kökten fazla bozulduğu; bulgunun Türkçeye özgü olduğu (İngilizcede to / from da aynı davranıyor); hal kırılganlığının sebebinin kesin olarak ek olduğu (başlangıç güveniyle ayırmaya çift sayısı yetmedi); Llama ve Qwen3-4B'de hal tarafının doğrulandığı (orada betimsel).

Bütün kararların ve sonuçların tarih sırasıyla kaydı: [notlar/ana_altyapi.md](notlar/ana_altyapi.md).

---

## Deney düzeni (kısaca)

1. TBMM tutanağından ~8 000 token'lık bir metin alınır (samanlık).
2. İçine tek bir cümle gizlenir (iğne): ör. "Yıllık rapor merkeze gönderildi." Başa, ortaya ya da sona.
3. Önbellek sıkıştırılır: SnapKV, ExpectedAttention, Knorm (StreamingLLM kontrol); 7 168'den 2 048 token'a altı bütçe. Soru bu aşamada görünmüyor.
4. Modele üç seçenekli soru sorulur: A) "merkeze gönderildi", B) "merkezden gönderildi", C) "metinde yok". Harf sırası altı şekilde döndürülür.
5. Her seçeneğin olasılığı kaydedilir; ölçü, modelin iki sürümü ayırma gücünün (ayrım) tam önbelleğe göre ne kadar düştüğü.

Hipotezler, ölçüler ve analiz kodu deneyden önce yazılıp donduruldu (ön kayıt). Ön kayıtsız her analiz "keşif" diye işaretli.

---

## Hangi dosya neyi üretiyor

GPU sütunu: koşu GPU ister mi (deneyler RTX 4090'lı, 24 GB'lık bir sistemde yürütüldü). Analiz betikleri ve madencilik CPU'da çalışır.

| Rapor bölümü | Koşu (notebook) | GPU | Analiz | Çıktı | Tür |
| --- | --- | --- | --- | --- | --- |
| Veri: TBMM tutanakları | `analiz/tbmm_onisleme.ipynb` | hayır | aynı notebook | `veri/tbmm_kunye.csv`, `veri/dogrulama_kunye.csv` | |
| Veri: çift seti | `deney/cift_uret.py` | hayır | | `veri/ana_ciftler_taslak.jsonl` | |
| Veri: token kaydı | `analiz/token_kayit.ipynb`, `deney/ozellik.py` | evet | | `sonuclar/token_kayit*/`, `sonuclar/token_ozellik*.csv.gz` | |
| Madencilik (sınıflandırma, Apriori, aykırı değer, kümeleme) | `analiz/madencilik.ipynb` | hayır | `analiz/madencilik.py` | `sonuclar/madencilik/` | |
| Ana deney H-A1–H-A4 | `analiz/test_kosu.ipynb` | evet | `analiz/test_analiz.py` (kilitli) | `sonuclar/test.csv`, `test_analiz_cikti.txt` | ön kayıtlı |
| Tavan (yuvarlanmamış ölçü) | `analiz/tavan_ham.ipynb` | evet | `analiz/tavan_ham_analiz.py` | `sonuclar/tavan_ham_cikti.txt` | keşif |
| Başlangıç güveni (tek harfli kök çiftleri) | `analiz/kokmin_tarama.ipynb`, `analiz/kokmin_sikistirma.ipynb` | evet | `analiz/kokmin_sikistirma_analiz.py` | `sonuclar/kokmin_sikistirma_cikti.txt` | keşif |
| H5 geri yükleme | `analiz/geri_yukleme.ipynb`, `analiz/geri_ingilizce.ipynb` | evet | `analiz/geri_analiz.py` | `sonuclar/geri_analiz_cikti.txt`, `ingilizce_geri_analiz_cikti.txt` | ön kayıtlı |
| H6 koruma kuralı ve rastgele kontrol | `analiz/koruma_yamali.ipynb` | evet | `analiz/koruma_test_analiz.py`, `analiz/koruma_rastgele_analiz.py` | `sonuclar/koruma_yamali_test_cikti.txt`, `koruma_yamali_rastgele_cikti.txt` | ön kayıtlı + keşif |
| Doğal (gerçek TBMM) iğneler | `analiz/dogal_koruma.ipynb` | evet | `analiz/dogal_koruma_analiz.py` | `sonuclar/dogal_koruma_cikti_dogal.txt` | keşif |
| Llama-3.1-8B tekrarı | `analiz/llama_test.ipynb` | evet | `analiz/llama_analiz_atla.py` | `sonuclar/llama_analiz_cikti.txt` | ön kayıtlı |
| Qwen3-4B tekrarı | `analiz/gece_qwen4b.ipynb` | evet | `analiz/llama_analiz_atla.py` | `sonuclar/qwen4b_analiz_cikti.txt` | ön kayıtlı |
| İngilizce set | `analiz/ingilizce_test.ipynb` | evet | `analiz/ingilizce_analiz.py` | `sonuclar/ingilizce_analiz_cikti.txt` | ön kayıtlı |
| Eki ayrı token yapmak | `analiz/bolme_test.ipynb` | evet | `analiz/bolme_analiz.py` | `sonuclar/bolme_analiz_cikti.txt` | keşif |
| Rapor tabloları ve şekil verileri | `analiz/rapor.ipynb` | hayır | `analiz/rapor.py` | `sonuclar/rapor/` | |

Öbür notebook'lar (pilot, soru biçimi, kuru koşular, koruma keşifleri) tasarım aşamasına ait; ne yaptıkları ve ne çıktığı `notlar/ana_altyapi.md`'de tarih sırasıyla.

**Ön kayıtlar:** `notlar/ana_deney_kayit.md` (ana deney), `notlar/ana_deney_kayit_llama.md`, `_qwen4b.md`, `_ingilizce.md`, `_geri.md`, `_geri_ingilizce.md`, `_koruma.md`; token düzeyi: `notlar/token_onkayit.md`.

---

## Yeniden üretim

GPU gerektirmeyen her şey eldeki sonuç dosyalarından yeniden üretilir:

- `analiz/rapor.ipynb`: rapordaki bütün tabloları ve şekil verilerini (`sonuclar/rapor/`) üretir ve 13 kayıtlı analiz çıktısının bire bir aynı çıktığını kontrol eder (son kontrol 14 Aralık: hepsi aynı).
- `analiz/madencilik.ipynb`: madencilik bölümünün tamamı (CPU'da ~30 dakika).
- Token özellikleri: `deney/ozellik.py` (zeyrek 0.1.3 + yama) üretir; olumsuzluk eşitlik kuralı `analiz/olumsuzluk_duzelt.py`, keşif sıklıkları `analiz/siklik_kesif.py` ile kayıtlı dosyalara uygulandı (§35). Duyarlılık: `analiz/aykiri_duyarlilik.py`, `analiz/ortak_cumle_duyarlilik.py`, `analiz/token_dogrulama_duzeltilmis.py`.

Ham TBMM metinleri depoda yok (`veri/ham/`, `veri/html/`); `analiz/tbmm_onisleme.ipynb` onları TBMM'nin sitesinden yeniden indirir ve temizler.

**Kurulum**

```bash
python -m venv ~/venvs/kvp && source ~/venvs/kvp/bin/activate
pip install -r requirements.txt
pip install notebook ipykernel && python -m ipykernel install --user --name kvp
```

Sürümler: kvpress 0.5.5, transformers 5.2.0, torch 2.14.1. Qwen3-8B, 8K bağlamda en çok ~18,4 GB GPU belleği kullanıyor. zeyrek 0.1.3'teki bir durum hatası için yama `deney/ozellik.py` içinde (`zeyrek_yama()`).

---

## Klasörler

| Klasör | İçerik |
| --- | --- |
| `deney/` | Deney kodu: `ana.py` (tek ön doldurma, çok yöntem × bütçe, 6 soru sırası), `cift_uret.py` (şablondan çift üretimi, zeyrek denetimi, belge ataması), `koruma.py` (koruma kuralları), `token_kayit.py` / `ozellik.py` (token kaydı ve biçimbilim özellikleri), `tbmm_indir.py` (tutanak indirme ve temizleme) |
| `analiz/` | Koşu ve analiz notebook'ları, analiz betikleri (`*_analiz.py`) |
| `veri/` | Şablonlar ve çiftler (`*.jsonl`), doğallık kontrolleri, TBMM künyesi |
| `sonuclar/` | Deney çıktıları (CSV), analiz çıktıları (`*_cikti.txt`), `madencilik/`, `rapor/` |
| `notlar/` | Ön kayıtlar, karar notları (`ana_altyapi.md`), pilot ve araştırma notları |

---

## Yapay zekâ kullanımı

Projede Anthropic'in Claude modelini araştırma asistanı olarak kullandık: deney ve analiz kodunun büyük kısmı, şablon ve İngilizce çeviri taslakları, sonuç özetleri ve rapor metin taslağı. Araştırma sorularının seçimi, deneylerin koşturulması, bütün çiftlerin elle kontrolü, sonuçların yorumuna dair kararlar ekibe ait.

## Kaynaklar

- Tasarım kararlarının kaynakları: [notlar/ana_altyapi.md](notlar/ana_altyapi.md#kaynaklar)
- kvpress (NVIDIA): https://github.com/NVIDIA/kvpress
- TBMM Genel Kurul tutanakları: https://www.tbmm.gov.tr/Tutanaklar/TutanakMetinleri
