# Rapor tabloları

`analiz/rapor.ipynb` üretir; elle değiştirmeyin. Aynı tablolar `t*.csv` olarak da var (Word'e yapıştırmak için).

## T1a. Veri kaynakları

| veri | belge | satir | satir_ne | aciklama |
|---|---|---|---|---|
| token kaydı, keşif | 54 | 432000 | token | iğnesiz TBMM metni; %89 kelime token'ı |
| token kaydı, doğrulama | 48 | 384000 | token | iğnesiz TBMM metni; %87 kelime token'ı |
| iğne deneyi, Qwen3-8B, Türkçe | 48 | 16383 | koşu | 129 çift, 6 koşul; samanlık = doğrulama belgeleri |
| iğne deneyi, Llama-3.1-8B, Türkçe | 48 | 16383 | koşu | 129 çift, 6 koşul; samanlık = doğrulama belgeleri |
| iğne deneyi, Qwen3-4B, Türkçe | 48 | 34959 | koşu | 129 çift, 10 koşul; samanlık = doğrulama belgeleri |
| iğne deneyi, Qwen3-8B, İngilizce | 48 | 16383 | koşu | 129 çift, 6 koşul; samanlık = doğrulama belgeleri |

## T1b. Eleme: kalan çift / başlangıç (iğnesiz eleme + K3)

| kurulum | hal eki (-e/-den) | kök | olumsuzluk |
|---|---|---|---|
| Qwen3-8B, Türkçe | 39 / 49 | 36 / 36 | 31 / 33 |
| Llama-3.1-8B, Türkçe | 4 / 49 | 22 / 36 | 29 / 33 |
| Qwen3-4B, Türkçe | 28 / 49 | 35 / 36 | 32 / 33 |
| Qwen3-8B, İngilizce | 42 / 49 | 34 / 36 | 31 / 33 |

## T2. Ön kayıtlı hipotezler (Qwen3-8B, Türkçe). p_holm: ön kayıtlı test; p_sablon: her şablon tek gözlem, düzeltilmemiş, tek yönlü

| hipotez | yontem | olcu | n | etki | ga | p_holm | p_sablon | karar |
|---|---|---|---|---|---|---|---|---|
| H-A1 | SnapKV | hal − kök, ayrım kaybı medyanı (üst bütçe) | 39/36 | 0.034 | [-0.040, 0.110] | 0.49 | 0.046 | zayıf |
| H-A2 | SnapKV | olumsuzluk − kök, ayrım kaybı medyanı (üst bütçe) | 31/36 | -0.007 | [-0.088, 0.044] | 1 | 0.66 | doğrulanmadı |
| H-A3 | SnapKV | olumsuzlukta eğilim kayması medyanı (alt bütçe) | 31 | -1.165 | [-1.659, -0.367] | 0.00014 | 0.00098 | doğrulandı |
| H-A4 | SnapKV | halde eğilim kayması medyanı (üst bütçe) | 39 | 0.126 | [0.012, 0.217] | 0.093 | 0.02 | zayıf |
| H-A1 | ExpectedAttention | hal − kök, ayrım kaybı medyanı (üst bütçe) | 39/36 | 0.116 | [0.048, 0.193] | 0.0014 | 0.0029 | doğrulandı |
| H-A2 | ExpectedAttention | olumsuzluk − kök, ayrım kaybı medyanı (üst bütçe) | 31/36 | -0.019 | [-0.068, 0.015] | 1 | 0.88 | doğrulanmadı |
| H-A3 | ExpectedAttention | olumsuzlukta eğilim kayması medyanı (alt bütçe) | 31 | -1.27 | [-1.967, -0.733] | 6.5e-06 | 0.00098 | doğrulandı |
| H-A4 | ExpectedAttention | halde eğilim kayması medyanı (üst bütçe) | 39 | 0.087 | [-0.255, 0.387] | 0.88 | 0.62 | zayıf |
| H5-1 | SnapKV | taban − ayırt edici token geri, kayıp | 39 | 0.226 | [0.149, 0.282] | 1.5e-09 | 3.8e-06 | doğrulandı |
| H5-1 | ExpectedAttention | taban − ayırt edici token geri, kayıp | 39 | 0.168 | [0.130, 0.232] | 1.1e-11 | 1.9e-06 | doğrulandı |
| H5-2 | SnapKV | rastgele − ayırt edici geri, kayıp | 39 | 0.222 | [0.153, 0.268] | 1.5e-09 | 3.8e-06 | doğrulandı |
| H5-2 | ExpectedAttention | rastgele − ayırt edici geri, kayıp | 39 | 0.169 | [0.126, 0.241] | 1.1e-11 | 1.9e-06 | doğrulandı |
| H5-3 | SnapKV | eğilim: ayırt edici geri − taban (alt) | 31 | 0.286 | [-0.079, 0.653] | 0.051 | 0.051 | zayıf |
| H5-3 | ExpectedAttention | eğilim: ayırt edici geri − taban (alt) | 31 | 0.852 | [0.280, 1.131] | 0.00015 | 0.0024 | doğrulandı |
| H6 | SnapKV | hal: kayıp(taban) − kayıp(koruma kuralı), yamalı zeyrek (§32) | 39 | 0.035 | [0.027, 0.057] | 9.4e-06 | 1.9e-05 | doğrulandı |
| H6 | ExpectedAttention | hal: kayıp(taban) − kayıp(koruma kuralı), yamalı zeyrek (§32) | 39 | 0.134 | [0.078, 0.203] | 7.9e-08 | 1.9e-06 | doğrulandı |

## T3. Token atılma sınıflandırması: doğrulama belgelerinde AUC [%95 GA, belge bootstrap]; taban (sabit tahmin) 0,5

| yontem | set | gradyan artırmalı ağaç (doğrulama AUC) | lojistik regresyon (doğrulama AUC) |
|---|---|---|---|
| SnapKV | konum | 0.853 [0.842, 0.865] | 0.826 [0.814, 0.839] |
| SnapKV | +yüzey | 0.865 [0.853, 0.878] | 0.838 [0.824, 0.853] |
| SnapKV | +biçimbilim | 0.867 [0.856, 0.880] | 0.839 [0.825, 0.854] |
| ExpectedAttention | konum | 0.835 [0.827, 0.841] | 0.815 [0.810, 0.821] |
| ExpectedAttention | +yüzey | 0.886 [0.881, 0.890] | 0.859 [0.854, 0.865] |
| ExpectedAttention | +biçimbilim | 0.900 [0.896, 0.905] | 0.870 [0.865, 0.876] |
| Knorm | konum | 0.670 [0.665, 0.675] | 0.667 [0.662, 0.673] |
| Knorm | +yüzey | 0.806 [0.802, 0.810] | 0.785 [0.783, 0.788] |
| Knorm | +biçimbilim | 0.831 [0.827, 0.834] | 0.800 [0.797, 0.803] |

## T4. Apriori: en güçlü kurallar, keşifte bulunup doğrulamada ölçülen

| yontem | kural (→ atıldı) | destek | keşif güveni | doğrulama güveni | keşif kaldıracı | doğrulama kaldıracı |
|---|---|---|---|---|---|---|
| SnapKV | hal=ilgi & konum=ilk_%10 | 0.005 | 0.771 | 0.812 | 1.44 | 1.52 |
| SnapKV | konum=ilk_%10 & token_ekte | 0.021 | 0.741 | 0.751 | 1.39 | 1.41 |
| SnapKV | konum=ilk_%10 & pos=Adj | 0.009 | 0.73 | 0.756 | 1.37 | 1.41 |
| SnapKV | konum=orta & olumsuzluk_eki | 0.006 | 0.708 | 0.621 | 1.32 | 1.16 |
| ExpectedAttention | kelime_basi & konum=orta & pos=Num | 0.008 | 0.791 | 0.742 | 1.46 | 1.38 |
| ExpectedAttention | kelime_ici & konum=orta & olumsuzluk_eki | 0.006 | 0.774 | 0.706 | 1.42 | 1.32 |
| ExpectedAttention | konum=orta & pos=Num | 0.01 | 0.77 | 0.744 | 1.42 | 1.39 |
| ExpectedAttention | konum=orta & pos=Pron | 0.008 | 0.758 | 0.743 | 1.4 | 1.38 |

## T5. Aykırı belgeler (Isolation Forest, %5)

| belge | bölüm | Isolation Forest skoru | sayı payı | büyük harf payı | IQR'a göre aykırı sütunlar |
|---|---|---|---|---|---|
| tbmm-28-2-038 | kesif | 0.786 | 0.142 | 0.41 | atilma_expected, atilma_knorm, pay_noktalama, pay_sayi, pay_buyuk_harf, ort_ek_sayisi, zeyrek_cozemedi |
| tbmm-28-4-032 | dogrulama | 0.759 | 0.132 | 0.393 | atilma_expected, pay_sayi, pay_buyuk_harf, ort_ek_sayisi, zeyrek_cozemedi |
| tbmm-28-4-008 | dogrulama | 0.651 | 0.008 | 0.25 | atilma_knorm, pay_noktalama, pay_buyuk_harf, ort_ek_sayisi |
| tbmm-28-2-043 | kesif | 0.65 | 0.069 | 0.199 | atilma_expected, pay_sayi, pay_buyuk_harf, ort_ek_sayisi |
| tbmm-28-2-039 | kesif | 0.627 | 0.021 | 0.239 | atilma_snapkv, pay_noktalama, pay_buyuk_harf, ort_ek_sayisi |
| tbmm-28-2-004 | kesif | 0.573 | 0.005 | 0.219 | pay_noktalama, pay_buyuk_harf |
| (bütün belgelerin medyanı) |  |  | 0.019 | 0.112 |  |

## T6. Çift düzeyi hata sınıflandırması (test çiftleri)

| hedef | özellik seti | eğitim / test satırı | testte pozitif oranı | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| doğru değil | temel | 12264 / 7608 | 0.294 | 0.757 | 0.891 |
| doğru değil | +kategori | 12264 / 7608 | 0.294 | 0.762 | 0.893 |
| doğru değil | +ek türü | 12264 / 7608 | 0.294 | 0.769 | 0.896 |
| karşı (ters okuma) | temel | 12264 / 7608 | 0.016 | 0.023 | 0.651 |
| karşı (ters okuma) | +kategori | 12264 / 7608 | 0.016 | 0.033 | 0.741 |
| karşı (ters okuma) | +ek türü | 12264 / 7608 | 0.016 | 0.035 | 0.745 |

## T7. Ders kontrol listesi ve madencilik.ipynb'deki yeri

| adim | ne | bolum | hucre |
|---|---|---|---|
| 1 | sütun isimleri | 1. Veriyi okuma ve tanıma | 4 |
| 2 | read_csv | 1. Veriyi okuma ve tanıma | 4 |
| 3 | head / tail | 1. Veriyi okuma ve tanıma | 4 |
| 4 | shape / size | 1. Veriyi okuma ve tanıma | 4 |
| 5 | info | 1. Veriyi okuma ve tanıma | 5 |
| 6 | unique | 1. Veriyi okuma ve tanıma | 5 |
| 7 | fillna | 2. Ön işleme | 8 |
| 8 | describe | 1. Veriyi okuma ve tanıma | 6 |
| 9 | dropna | 2. Ön işleme | 8 |
| 10 | duplicated | 2. Ön işleme | 8 |
| 11 | isnull().sum() | 2. Ön işleme | 8 |
| 12 | aykırı değer | 2. Ön işleme | 8 |
| 13 | kategorik → sayısal (get_dummies) | 2. Ön işleme | 8 |
| 14 | normalizasyon | 3. Sınıflandırma: "bu token atılır mı?" | 10 |
| 15 | doğruluk ölçüleri (karışıklık matrisi, doğruluk) | 3. Sınıflandırma: "bu token atılır mı?" | 10 |
| 16 | hiperparametre optimizasyonu | 3. Sınıflandırma: "bu token atılır mı?" | 10 |
