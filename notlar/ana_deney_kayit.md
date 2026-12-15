# Ana deney ön kaydı (KİLİTLİ, 3 Kasım 2026)

Tarih: 2 Kasım 2026 (taslak), **3 Kasım 2026 kilitlendi**. **Durum: kilitli.** Emre'nin onayıyla (3 Kasım, 11:05). Kilit commit'i bu dosyanın tarihini kanıtlar; kod ve analiz kodu (`deney/`, `analiz/test_analiz.py`) o commit'teki hâliyle geçerlidir. Kilitten sonra test bölümü bir kez çalıştırılır. Sonuç görüldükten sonraki her değişiklik en alttaki "Sapmalar" bölümüne yazılır.

Dayanaklar: `notlar/ana_altyapi.md` (A1–A5, bölüm 8–13; §12–13 kuru koşu keşif sonuçları), `notlar/pilot_karari.md` (D1–D11), GPT değerlendirmesi (`/mnt/project-files/notlar/gpt_raporu_degerlendirme.md`).

## 1. Soru

Sıkıştırma, Türkçede anlamı değiştiren ekleri taşıyan ayrımları (hal eki, olumsuzluk), ek içermeyen bir ayrımdan (kök kontrolü) daha çok bozuyor mu? Bozuyorsa model hangi yöne kayıyor?

## 2. Veri

- **Çiftler:** `veri/sablon_taslak.jsonl` → `deney/cift_uret.py`. Kategoriler: hal eki (-e/-den, -de/-den, -e/-de), olumsuzluk (5 zaman + "değil"), yokluk (-li/-siz, ikincil), kök kontrolü (24 şablon, 72 çift: 15 isim şablonu aynı hal ekiyle farklı yer adı, "merkeze / şubeye gönderildi"; 9 fiil şablonu aynı zamanla farklı fiil, "onaylandı / reddedildi"; 22'si 2. parti bölmesiyle, 2'si 3. partide).
- **Bölme:** şablonlar kategori × ek türü × fiil yönü içinde eğitim / geliştirme / test (~%60/20/20, tohum 0). 2. parti (24 yeni -e/-den şablonu, 2 Kasım) ayrı bölünür: ~%25/25/50, test gücü için; 1. partinin bölmesi değişmez (K3 ön izlemede eğitim + geliştirmesi görüldü). 3. parti (6 -e/-den, 5 olumsuzluk ve 2 kök şablonu, 2–3 Kasım) tamamen teste gider. Kök gözden geçirmesinde 3 test çifti çıktığı için 2 kök şablonu eklendi; kök testi 36 çift. Belgeler de bölünür: eğitim ve geliştirme çiftleri keşif belgelerine (TBMM 28/2–3, 54 belge), test çiftleri doğrulama belgelerine (27/5, 28/4, 48 belge). Test hem yeni şablon hem yeni belge.
- **Doğallık gözden geçirmesi:** Emre ve Mert her çifte "doğal mı" ve "anlam farklı mı" (E/H) dedi; H alan çiftler şablon dosyasında `cikar` ile işaretlenir ve üretilmez (çift numaraları ve belge sırası değişmesin diye listede kalır). Kök çiftlerini Emre gözden geçirdi.
- **Belge seçimi:** seçenek kelimeleri ve gövde samanlığın ilk 8000 token'ında geçmez (`cift_uret.py --belge-ata`).
- **Tasarım kararları yalnızca eğitim ve geliştirme ile alınır.** Test bu belgeyle kilitlenene kadar çalıştırılmaz.

## 3. Koşullar

| Boyut | Değer |
| --- | --- |
| Model | Qwen3-8B, bf16, sdpa, düşünme kapalı. Llama ayrı bir ek kayıtla |
| Bağlam | 8000 token |
| Konum | baş / orta / son |
| Yöntem | SnapKV, ExpectedAttention (ana); Knorm (ayrı raporlanır); StreamingLLM (yalnız son konum, kontrol) |
| Bütçe | 7168, 6144, 5120, 4096, 3072, 2048 |
| Soru yeri | Ana: sıkıştırmadan sonra. Kontrol: soru önce, orta konum, SnapKV / ExpectedAttention / Knorm, 4096 ve 2048 (ana ile ortak bütçe) ile 512 |
| Soru | "Metne göre aşağıdakilerden hangisi doğru?" + iğnenin iki sürümü tam cümle + "Metinde bu bilgi yok", 6 harf sırası (A5) |
| Kontrol | Çift başına iğnesiz (tam önbellek); tam önbellek her bağlamda |
| Serbest cevap | Geliştirme bölümünde, ilk soru sırasında 8 token. Kuru koşu 2'de yapıldı: model yalnız harf üretiyor, üretilen harf ilk sıranın en olası harfiyle 980/980 aynı. Testte tekrarlanmaz |

Kod: `deney/ana.py`, kilit commit'indeki hâli. K2: tek ön doldurma kvpress ile bit düzeyinde aynı (240/240).

## 4. Ölçüler

Her bağlam (çift × sürüm × konum) ve koşul için, 6 sıranın olasılık ortalaması (`p_dogru`, `p_karsi`, `p_yok`). Ham A+B+C kütlesi (`kutle`) ayrıca kaydedilir.

- **Birincil: `ayrim`.** L = log(p(seçenek 0) / p(seçenek 1)), olasılıklara 1e-4 eklenerek. `ayrim` = L(v1) − L(v2), aynı çift, konum ve koşulda. Model iki sürümü ne kadar ayırıyor.
- **`egilim`** = (L(v1) + L(v2)) / 2. İki sürüm birlikte hangi tarafa kayıyor (+ = "-e" / olumlu / ilk şehir).
- **Cevap türü:** en yüksek olasılık 0,5'in altındaysa **kararsız**; değilse en yüksek olasılığa göre doğru / karşı / yok. Eşitlikte (fark < 1e-6) kararsız.
- **`d_karsi`** = p_karşı − aynı bağlamın tam önbellekteki p_karşı.
- Tutulma oranları (`igne_`, `kelime_`, `ek_`, `fark_`, `fark_sonrasi_`, `fark_tam_tutulan`) mekanizma için, betimsel.

## 5. Eleme (K3)

Bir bağlam, tam önbellekte cevap türü "doğru" değilse o bağlamın bütün koşullarından çıkar. `ayrim` için iki sürüm de kalmalı. **Ayırt etme şartı:** bir çift, bir konumda tam önbellekteki `ayrim` < 4,4 ise (iki sürüm ~%90 ayrılmıyor) o konumda çıkar. Gerekçe: K3 ön izlemede (karar notu §11) birçok hal çifti tam önbellekte ayrılmadı; ayrılmayan çiftte sıkıştırmanın etkisi ölçülemez. İğnesiz koşulda (iğne yok, tam önbellek) model iki seçenekten birine > 0,9 olasılık veriyorsa (cevabı metinden değil önbilgisinden geliyor) o **çift** çıkar (kuru koşuda 209 çiftten 1). **Kategori başına çıkarılan çift ve şablon sayısı raporlanır.** Kalan çift sayısı (iğnesiz ve K3 sonrası, en az bir konumda kalan) bir grupta (hal -e/-den, olumsuzluk, kök) 30'un altına düşerse o grubu içeren hipotezler yalnızca betimsel raporlanır. Beklenen test sayıları (kuru koşudaki geçme oranlarıyla): hal -e/-den ~45, olumsuzluk ~32, kök ~35.

## 6. Hipotezler (test bölümü, SnapKV ve ExpectedAttention ayrı ayrı)

Analiz birimi **çift**: önce her çift için konumlar üzerinden ortalama alınır. Bütçe grubu: **üst** (5120–7168) ve **alt** (2048–4096).

| Kod | Hipotez | Ölçü | Test |
| --- | --- | --- | --- |
| H-A1 | Üst bütçelerde ayrımın tam önbelleğe göre göreli kaybı, hal ekinde (yalnız -e/-den) kök kontrolünden büyük | 1 − ayrim(sıkıştırma) / ayrim(tam), çift başına | Mann–Whitney U, tek yönlü (hal > kök) |
| H-A2 | Aynısı, olumsuzluk için | aynı | aynı (olumsuzluk > kök) |
| H-A3 | **Alt bütçelerde (2048–4096)** olumsuzlukta eğilim olumsuz tarafa kayar | egilim(sıkıştırma) − egilim(tam), çift başına | Wilcoxon işaretli sıra, tek yönlü (< 0) |
| H-A4 | Üst bütçelerde hal ekinde eğilim "-e" tarafına kayar | aynı | Wilcoxon, tek yönlü (> 0) |

- 4 hipotez × 2 yöntem = 8 test, Holm, α = 0,05.
- **Analiz kodu:** `analiz/test_analiz.py` (kilitle birlikte donar; kuru koşu verisinde denendi). Çalıştırma: `python analiz/test_analiz.py sonuclar/test.csv`.
- Etki: medyan fark ve şablon düzeyinde küme bootstrap %95 GA (2000 tekrar, tohum 0).
- H-A3 ve H-A4 keşifte görüldü (soru biçimi testi, 10 çift); burada sınanıyor. Kuru koşuda (eğitim + geliştirme, karar notu §12) H-A1, H-A3, H-A4 yönünde sonuç çıktı, H-A2 çıkmadı; H-A2 yine de yazıldığı gibi sınanır. **H-A3 kilitten önce alt bütçeye taşındı** (Emre'nin kararı, 3 Kasım): kuru koşuda kayma üstte küçük (−0,04 / −0,08), altta büyük (−0,75 / −1,12); test n'siyle güç üstte ~0,2–0,3, altta ~0,7–0,9 (karar notu §14). Test verisi görülmeden, yalnız eğitim + geliştirmeye dayanarak.
- **Duyarlılık (betimsel, Holm dışı):** kök çiftlerinin tam önbellekteki ayrımı hal çiftlerinden yüksek (kuru koşu medyanı ~18'e ~9). Bu yüzden H-A1 ve H-A2, yalnız tam önbellekte `ayrim` ≥ 15 olan çiftlerle de raporlanır.
- Karar kuralı: Holm sonrası p < 0,05 ve yön doğru → doğrulandı; yön doğru, p ≥ 0,05 → zayıf; yön ters → doğrulanmadı.

**-de/-den ve -e/-de:** hipotez testine girmez; "anlamca yakın ek çiftleri" olarak betimsel raporlanır (K3 ön izlemede tam önbellekte ayrım medyanı 2,6–2,7; çoğu çift aynı olayı anlatıyor). Emre'nin kararı, 2 Kasım.

**İkincil (betimsel, test yok):** cevap türü dağılımı bütçe × kategori; "karşı" üreten benzersiz çift ve şablon sayısı; alt bütçeler; Knorm (kararsız payı dahil); konum; soru önce kontrolü (kuru koşu 2'de soru önce iken SnapKV ve ExpectedAttention 512'de bile ~%97 doğru; bulgunun "soruyu bilmeden sıkıştırma"ya özgü olduğunu göstermek için raporlanır); ses değişkenleri; fiil yönü; karışık etkili lojistik model (çift, şablon, belge rastgele etkiler).

## 7. Madencilik (H-3)

- **Görev:** bağlam × koşul düzeyinde "doğru değil" (ve ayrıca "karşı") tahmini; çift düzeyinde ayrım kaybı regresyonu.
- **Özellik setleri:** temel = yöntem, bütçe, konum, iğne token sayısı, kelimenin alt token sayısı, ek ayrı token mı, parçalar, log_p_igne; + kategori; + ince biçim (ek türü, ses değişkeni, fiil yönü, kelime sıklığı).
- **Doğrulama:** iki ayrı gruplu çapraz doğrulama: şablona göre ve belgeye göre. Aynı çiftin iki sürümü, bütün konum ve bütçeleri aynı katlamada.
- **Ölçüt:** PR-AUC (pozitif sınıf oranıyla birlikte), regresyonda R². Kazanç = set farkı, katlamalar üzerinden bootstrap GA. Ön koşul: temel set yeterince güçlü (tokenlaşma özellikleri dahil).
- SHAP ve Apriori betimseldir, nedensellik iddiası taşımaz.

## 8. Ayrı ek kayıtla gelecekler

- **Geri yükleme müdahalesi (H5):** sıkıştırılmış önbelleğe ayırt edici token'ların KV kayıtlarını tam önbellekten geri koymak; kontrol olarak aynı sayıda katman-kafa-konum kaydını rastgele geri koymak; bütçe eşit sürümde eklenen kadar kaydı en düşük puanlılardan çıkarmak.
- **Seçim aktarma:** soruyu gören koşulun seçtiği metin konumlarını soru içermeyen önbelleğe uygulayıp soruyu sonra sormak.
- **Llama-3.1-8B** ve **İngilizce** set. İngilizce çiftler (`veri/ingilizce_ciftler.xlsx`) bir yapay zekâ modeliyle çevrildi ve kontrol edildi; test bölümünden rastgele 20 satır (tohum 2026) Emre tarafından kontrol edildi: 18 sorunsuz, 1 doğallık notu ("without a fee", ek ↔ kelime eşlemesi için bilerek bırakıldı), 1 yanlış alarm.

## 9. Kilit öncesi yapılacaklar

- [x] Şablon gözden geçirme (Emre + Mert), 1. parti
- [x] 2. ve 3. parti gözden geçirmesi (Emre)
- [x] Kök şablonlarının gözden geçirmesi (Emre, 3 Kasım): 66 çiftten 7'si H, `cikar`; 3. parti 2 kök şablonu (6 çift)
- [x] 3. parti kök çiftlerinin gözden geçirmesi (Emre, 3 Kasım): 6/6 E
- [x] `cift_uret.py --belge-ata` (Korkut); çift dosyası `veri/ana_ciftler_taslak.jsonl` (belge atanmış)
- [x] Eğitim + geliştirme ile kuru koşu (155 dk, karar notu §12) ve kuru koşu 2 (soru önce, serbest; §13)
- [x] Kilit öncesi denetim (karar notu §14), H-A3 alt bütçeye
- [x] Emre onayı → kilit commit'i (3 Kasım)

## Sapmalar

Yok (3 Kasım). Test koşusu ve analiz kilitli kodla (46f1107) yapıldı; sonuçlar karar notu §15. Testten sonra yapılan her ek analiz "keşif" diye işaretlenir.

**Sapma 1 (16 Aralık; kod plana uyduruldu, plan değişmedi).** Bağımsız bir değerlendirme iki uygulama farkı buldu (karar notu §36):
1. K3'ün ilk şartı (§5: tam önbellekte cevap türü "doğru" değilse bağlam çıkar) kodda `cevap == "dogru"` ile, yani üç seçeneğin en büyüğüyle uygulanmıştı; §4'teki cevap türü tanımı (en yüksek olasılık 0,5'in altındaysa kararsız) atlanmıştı. Test verisinde bu tek bir bağlamı etkiliyor (ana-hal-100 / v2 / orta, en yüksek olasılık 0,4351). Kod plana göre düzeltildi (`test_analiz.py` ve aynı K3'ü kullanan bütün analizler). Birincil sonuç: H-A1 ExpectedAttention 0,116 → 0,135 [0,055; 0,197], p_Holm 0,0014 → 0,00075 (doğrulandı); SnapKV 0,034 (zayıf, aynı); H-A2, H-A3 aynı; H-A4 SnapKV 0,126 → 0,120 (zayıf). Hal 39 çift, 84 → 83 çift-konum.
2. 30 çift eşiği (§5) yalnız bütün test verisinde sayılıyordu; ek filtreli duyarlılık analizlerinde (ör. ortak cümleli çiftler çıkarılınca kök 25 çift) yeniden sayılmıyordu. `hipotezler(kosul=...)` artık eşiği alt kümede yeniden uyguluyor; 30'un altına düşen grubu içeren hipotez "betimsel (n<30)" yazılıyor.

