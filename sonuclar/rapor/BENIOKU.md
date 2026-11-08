# sonuclar/rapor

Rapor ve sunumdaki şekiller için çizime hazır sayılar. `analiz/rapor.ipynb` üretir, elle değiştirmeyin. Şekilleri Emre ve Mert çizer; buradaki dosyalar yalnız sayı. Tablolar (T1–T7) `tablolar.md` ve `t*.csv`.

Ortak sözcükler: **grup** hal (-e/-den), kok, olumsuzluk. **butce** sıkıştırmadan sonra kalan token sayısı (bağlam ~8 000 token). **ayrım kaybı** iki sürümü ayırma gücünün ne kadarının gittiği (0 = hiç, 1 = tamamı). **GA** %95 güven aralığı, şablon bootstrap (aynı şablondan çiftler birlikte çekilir).

## Ş2. Bütçeye göre cevap türleri, grup başına

Her satır yöntem × grup × bütçe; dogru / yok / karsi / kararsiz oranları toplamı 1. butce 0 = tam önbellek. kararsiz: hiçbir seçenek 0,5'i geçmiyor. Yığılmış çubuk için.

- `cevap_turleri.csv`: yontem, grup, butce, n_baglam, dogru, yok, karsi, kararsiz

## Ş3. Olumlu ve olumsuz sürümde doğru cevabın olasılığı

Olumsuzluk çiftleri. surum olumlu / olumsuz; p_dogru çift ortalaması, ga_alt–ga_ust şablon bootstrap %95 aralığı; p_yok ve p_karsi aynı satırda (olumlu sürüm çoğunlukla 'metinde yok'a kayıyor).

- `olumsuzluk_surum.csv`: yontem, butce, surum, n_cift, p_dogru, ga_alt, ga_ust, p_yok, p_karsi

## Ş4. Hal, kök, olumsuzluk: bütçeye göre ayrım kaybı

olcu = ayrim_kaybi (ön kayıtlı ölçü) ya da p_dogru_dususu (tavanı olmayan ölçü). medyan çift medyanı, ga_alt–ga_ust şablon bootstrap. İki ölçü alçak bütçede ayrışıyor: ikisini de göstermek dürüst olan.

- `kayip_butce.csv`: yontem, olcu, grup, butce, n_cift, medyan, ga_alt, ga_ust

## Ş5. Token haritası: gerçek bir TBMM cümlesi

5 aday cümle (cumle_no); her satır bir token. *_4096: o token'ı tutan katman × kafa payı, *_tuttu: >= 0,5. kok_tutuldu_ek_atildi işaretli kelimeler örnek. Yaygınlık token_haritasi_ozet.csv'de: SnapKV ve ExpectedAttention kelimeyi çoğunlukla bütün olarak tutuyor ya da atıyor, 'kök kalır ek gider' tersinden pek sık değil; Knorm'da çok sık.

- `token_haritasi.csv`: cumle_no, belge_id, belge_poz, token, kelime, kelime_ici_sira, hal, kok_tutuldu_ek_atildi, snapkv_4096, expected_4096, knorm_4096, snapkv_tuttu, expected_tuttu, knorm_tuttu

## Ş6. Sınıflandırma: özellik setleri ve aile önemi

siniflandirma: doğrulama belgelerinde AUC ve %95 GA (set = konum / +yüzey / +biçimbilim, model = lojistik / agac). onem: aile karıştırılınca AUC düşüşü.

- `siniflandirma.csv`: yontem, set, model, ic_ayar_auc, dogrulama_auc, ga_alt, ga_ust, dogrulama_pr_auc, dogruluk, pozitif_orani, parametre, sure_sn, ic_ice_kesif_auc
- `onem.csv`: yontem, aile, sutun, auc_dusus, sd

## Ş7. Hal türüne göre atılma oranı, keşif ve doğrulama

Hal eki token'ının 4096'da atılma oranı; keşif ve doğrulama belgeleri ayrı sütun.

- `hal_atilma.csv`: yontem, hal, dogrulama, kesif

## Ş8. Küme profilleri (k = 3)

Kümeler: k-means, 129 test çifti. karsiya_kayma / yoka_kayma: tam önbelleğe göre olasılık değişimi, yöntem × bütçe. en_cok_grup: kümede en kalabalık dilbilgisi grubu.

- `kume_k3_profil.csv`: kume, n_cift, en_cok_grup, yontem, butce, karsiya_kayma, yoka_kayma

## Ş9. Müdahale merdiveni

sira 1–5: taban, rastgele token geri, ek koruma kuralı (yalnız Türkçe), ayırt edici token geri, iğnenin tamamı geri. medyan_kayip: bütün bütçelerde (2048–7168) çift medyanı ayrım kaybı; dil TR / EN.

- `mudahale.csv`: dil, sira, mudahale, yontem, grup, n_cift, medyan_kayip, ga_alt, ga_ust

## Ş10. Genelleme: dört kurulumda etki ve güven aralığı

Ön kayıtlı H-A1–H-A4 her kurulumun kendi analizinden (etki, %95 GA, Holm p, karar). Llama'da hal 4 çift kaldı: ön kayıtlı satırlar betimsel; 'keşif: K3 ayrım eşiği 0' satırları ayrıca.

- `genelleme.csv`: kurulum, tur, hipotez, yontem, n_1, n_2, etki, ga_alt, ga_ust, p_holm, karar
