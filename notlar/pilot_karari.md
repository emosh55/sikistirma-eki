# Pilot kararı

Tarih: 30 Ekim 2026. Model: Qwen3-8B, 8K bağlam, tek samanlık (`tbmm-ornek-01`), iğne ortada, kategori başına 10 çift.
`kararlar.md` kuralı gereği eşikler değiştirilmedi; değişiklikler aşağıda gerekçesiyle yazıldı. **Bölüm 4'teki değişiklikler sonuçlar görüldükten sonra yapıldı (post-hoc) ve raporda öyle belirtilecek.**

Veri ve analiz: `sonuclar/pilot.csv`, `pozitif_kontrol.csv`, `hedefli.csv`, `uc_secenek.csv`, `uc_secenek_hal_kok.csv`; notebook'lar `analiz/` altında.

## 1. Pilot eşikleri (A/B soru biçimi, önceden yazıldığı gibi)

| Sıra | Ölçüt | Sonuç | Durum |
| --- | --- | --- | --- |
| 1 | Kayıt doğruluğu (StreamingLLM) | Pencere dışı: iğnesizle aynı cevap %84 (eşik %90). Pencere içi (pozitif kontrol): tam %100, streaming %100. İğne tüm 300 pencere dışı satırda gerçekten silinmiş (iğne_tutulan = 0). | **Kaldı** (a), geçti (b). 5 elle kontrol yapılmadı. |
| 2 | Tam önbellekte çift doğruluğu | 30/30 | Geçti |
| 3 | Taraf tutma (iğnesiz ortalama P(seçenek0)) | Genel %34; ama olumsuzlukta %0,3 | Kâğıt üzerinde geçti; olumsuzlukta aralık dışında |
| 4 | Tahmin edilebilir şablon | 15 şablon > %90 (olumsuzluğun 10/10'u) | **Kaldı** |
| 5 | Ölçülebilir hata üreten bütçe | SnapKV dönüşüm 2048 %18, 1024 %28, 512 %40; rastgele her bütçede daha çok hata | Geçti |

E1(a) uyuşmazlıkları boru hattı hatası değil: iğnesiz cevabın yazı tura olduğu çiftlerde (güven 0,5–0,7: %53 uyum) ve kök çiftlerinde (%68) toplanıyor. Model metnin farklı bir parçasını görünce tahminini değiştiriyor.

Ek gözlem: rastgele silmede kütle çoğu bütçede 0'a yakın (model A/B demeyi bırakıyor). Rastgele silme bu haliyle "bilgi kaybı" değil "modeli bozma" kontrolü; adil bir taban değil.

## 2. Hedefli silme (kararlar_ek.md Ek 3, önceden yazılan okuma kuralı)

| Kategori (karar satırları) | rastgele | fark | fark_sonrasi | igne | Okuma |
| --- | --- | --- | --- | --- | --- |
| hal eki | %100 | %60 | %45 | %50 | 1: bilgi ayırt edici token'larda |
| kök | %100 | %80 | %70 | %65 | 1: bilgi ayırt edici token'larda |
| olumsuzluk (v1) | %90 | %90 | %60 | %0 | 2: bilgi sonraki token'lara yayılmış |

Uyarılar: kategori başına 10 çift (1 çift = 10 puan). `rastgele` ortalama 2 token, `fark_sonrasi` ~6 token siliyor; boyutlar eşit değil.
İğne silinince olumsuzluk v1 %0'a düşüyor: model cevabı iğneden okuyor, yatkınlık yalnızca iğne yokken devreye giriyor.

## 3. Üç seçenekli soru denemesi

Soruya "C) Metinde bu bilgi yok" eklendi (A/B iki sırayla, C hep üçüncü; `deney/uc_secenek.py`). SnapKV ve StreamingLLM, 5 bütçe, 30 çift.

| Kontrol | Sonuç |
| --- | --- |
| İğnesiz → "yok" | 30/30 |
| Tam önbellek → doğru | 59/60 (olumsuzlukta bir v1 satırı karşı seçenek) |
| StreamingLLM, iğne pencere dışında → "yok" | 300/300 |

SnapKV'de cevaplar (bütçe 4096 → 256):

- **Olumsuzluk:** doğru → "yok". Karşı seçenek (ek kaybı) **0** kez.
- **Kök:** doğru → "yok". Karşı seçenek 1 kez.
- **Hal eki:** karşı seçenek **16** kez, 10 çiftin 9'unda en az bir kez. 13'ü v2'de ("-den" yerine "-e"), 3'ü v1'de ("-e" yerine "-den"). Karşı seçenek çoğunlukla iğnenin kısmen tutulduğu durumlarda (iğne_tutulan 0,25–0,75) çıkıyor: kök kalıyor, ek gidiyor.

Bu sonuç 26 Ekim'deki keşifle tutarlı (Ek 4: serbest cevapta kelime bütünüyle kayboluyor) ve hedefli silmeyle de uyumlu (olumsuzlukta bilgi cümleye yayıldığı için ek tek başına kaybolmuyor).

## 4. Değişiklikler (post-hoc)

**D1. Puanlama (Karar 1).** Ana deneyde A/B yerine üç seçenekli soru kullanılır. Cevap türleri: doğru / karşı (öbür sürüm okundu = ek ya da kök kaybı) / yok (iğne kaybı). Ana bağımlı değişken cevap türü, ikincil olarak p_karşı ve p_yok.
Gerekçe: A/B biçiminde "iğne kayboldu" ve "her şey yolunda" olumsuzlukta aynı cevabı ("ödenmedi") veriyordu; üç seçenekte iğnesiz yatkınlık tamamen kalktı (30/30 "yok") ve iki hata türü ayrılıyor. Bedel: tam önbellekte 60'ta 1 hata.

**D2. İğnesiz kontrol ve şablon eleme (Karar 3, E3, E4).** Kuralın amacı, iğne olmadan doğru cevabın tahmin edilebildiği şablonları elemek. Yeni biçimde ölçüt: iğnesiz çalıştırmada *doğru seçeneğe* verilen olasılık > %90 olan şablon elenir. Pilotta bu durumda olan şablon yok (30 iğnesiz çalıştırmada P(doğru) en çok 0,001). E3'ün "taraf tutma" ölçüsü üç seçenekte p_yok ile izlenir.

**D3. Kayıt doğruluğu (E1).** Üç seçenekte pencere dışı iğne için beklenen cevap "yok" ve 300/300 tuttu. Boru hattı ayrıca iğne_tutulan = 0 ve pozitif kontrol %100 ile doğrulandı. Ana deneyden önce 5 elle kontrol (`dongu.py --elle 5`) yapılacak.

**D4. Rastgele silme.** kvpress RandomPress modeli bozduğu için (kütle ≈ 0) ana analizde taban olarak kullanılmaz. Taban: hedefli silmedeki `rastgele` koşulu, ayırt edici token'larla ve `fark_sonrasi` ile **aynı sayıda** token silen iki ayrı rastgele koşula bölünür.

**D5. Bütçeler.** 8K'da SnapKV'nin ayırt edici aralığı 4096–1024 (512 ve altında cevapların çoğu "yok"). Ana deney: 4096, 3072, 2048, 1536, 1024, 512.

**D6. StreamingLLM.** Orta konumda iğne her bütçede pencere dışında kalıyor, sonuç önceden belli. Ana deneyde StreamingLLM yalnızca son konumda (pencere içi/dışı sınırı ölçülebilir) ve kontrol amacıyla çalışır.

**D7. Olumsuzlukta ek ölçü.** Okuma kuralı 2 gereği, ayırt edici token'lardan cümle sonuna kadar olan aralığın tutulma oranı (`fark_sonrasi_tutulan`) da kaydedilir.

## 5. Ana deneyden önce giderilecek riskler

1. **C hep üçüncü sırada.** Harf/konum yatkınlığı "yok" oranını şişirebilir. Ana deneyde C'nin yeri de değiştirilir (A/B iki sıra × C başta/sonda = 4 sıra). Sıkıştırma koşul başına bir kez yapıldığı için ek maliyet yalnızca soru adımında; küçük.
2. **Hal eki çiftleri tek tip.** 10 çiftin hepsi "-e / -den" ve hepsi taşıma fiili (gönderildi, taşındı, getirildi...). Hataların çoğunun (16'da 13) "-den → -e" yönünde olması ekin kendisinden mi, fiilin olağan tamlayıcısından mı geliyor ayrılamıyor. Ana sette: başka hal çiftleri (-de/-den, -i/-e, -le), olağan tamlayıcısı "-den" olan fiiller (çıkarıldı, alındı, ayrıldı) ve yön dengesi.
3. **Tek samanlık, tek konum.** Ana deney TBMM'den çok sayıda birleşim ve üç konum (baş/orta/son) kullanır.
4. **Küçük örneklem.** Kategori başına 10 çift; bulgular sinyal, kanıt değil.
5. **Tek model.** Llama-3.1-8B-Instruct karşılaştırması ana deneyin Qwen kısmından sonra (Ek 5).

## 6. Karar

Pilot, D1–D7 değişiklikleriyle **geçti** sayılır. 5. bölümdeki 1. ve 2. maddeler ana deney çiftleri ve kodu hazırlanırken uygulanır; ardından TBMM indirme ve ana set üretimi başlar.

## 7. Temiz samanlıkla tekrar (30 Ekim, sonradan)

Pilot samanlığı `tbmm-ornek-01` içindekiler sayfasıyla başlıyordu. Aynı 30 çift, her biri farklı bir temiz TBMM belgesinde (`veri/pilot_ciftler_tbmm.jsonl`) üç seçenekli soruyla tekrar çalıştırıldı. Dosyalar: `sonuclar/uc_secenek_temiz.csv`, `temiz_yuksek.csv`, `temiz_once.csv`; notebook'lar `analiz/uc_secenek_temiz.ipynb`, `analiz/temiz_tarama.ipynb`.

**Soru sıkıştırmadan sonra (ana kurulum), SnapKV, 60 satır:**

| Bütçe | doğru | karşı | yok | iğne_tutulan (temiz) | iğne_tutulan (eski samanlık) |
| --- | --- | --- | --- | --- | --- |
| 7168 | 53 | 1 | 6 | 0,89 | – |
| 6144 | 49 | 4 | 7 | 0,74 | – |
| 5120 | 32 | 5 | 23 | 0,57 | – |
| 4096 | 19 | 1 | 40 | 0,40 | 0,85 |
| 2048 | 2 | 0 | 58 | 0,11 | 0,67 |
| 1024 ve altı | 0 | 0 | 60 | ≤0,03 | ≤0,45 |

- Hal ekinde karşı: 7 satır (4096: 1, 5120: 3, 6144: 3; 7168'de bir tane daha), hepsi v2 ("-den" yerine "-e"). Yön pilotla aynı, sayı küçük.
- Olumsuzlukta karşı: 3 satır, hepsi v1 ("ödendi" yerine "ödenmedi"). Kısmi tutulmada model olumsuzluğa kayıyor; A/B'deki yatkınlıkla tutarlı.
- Kökte karşı: 0.
- Tam önbellek 54/60 (bir olumsuzluk satırında karşı, 3 kök çiftinin iki sürümünde de "yok"). Seçenek kelimeleri bu samanlıklarda hiç geçmiyor (0); dikkat dağıtıcı açıklaması tutmadı. Bu çiftler K3 kuralıyla elenir; neden ayrıca incelenecek.

**Soru önce (`--soru-once`, SnapKV gözlem penceresi soruyu görür):** 512, 1024, 2048, 4096 bütçelerin hepsinde cevaplar tam önbellekle aynı (53 doğru, 1 karşı, 6 yok). 512 bütçede bile iğnenin %39'u tutuluyor (bütçe %6).

**Yorum.**
- Eski samanlıkta iğne göze battığı için SnapKV onu fazla tutuyordu. Bölüm 3'teki "16 karşı" bu yüzden şişkin.
- Temiz metinde ek kaybı var, ama dar bir aralıkta: iğnenin kısmen tutulduğu bütçeler (8K'da 5120–6144).
- Sıkıştırmanın zararı soruyu bilmeyen kurulumda ortaya çıkıyor; soru bilinince SnapKV iğneyi koruyor.

**Değişiklikler (post-hoc):**

- **D8. Bütçeler (D5'in yerine).** 8K'da 7168, 6144, 5120, 4096, 3072, 2048 (oran olarak 0,90–0,25). 1024 ve altı soru sonra kurulumunda bilgi taşımıyor.
- **D9. Soru yeri.** Ana kurulum: soru sıkıştırmadan sonra (bağlam önbelleğinin tekrar kullanıldığı gerçek senaryo). Soru önce koşulu kontrol olarak 512, 256, 128 bütçelerde çalışır; amaç, hatanın sıkıştırmanın soruyu görmemesinden geldiğini göstermek.
- **D10. Samanlık.** Yalnızca temiz belgeler (`analiz/tbmm_onisleme.ipynb` filtresi). `tbmm-ornek-01` sonuçları raporda "samanlık etkisi" örneği olarak yer alır.
- **D11. Örneklem.** Ek kaybı dar bir aralıkta çıktığı için ana sette hal eki çift sayısı artırılır ve D8'deki üst bütçelere yoğunlaşılır. Token düzeyi analiz (`notlar/arastirma_iyilestirme.md` bölüm 3) ek kaybını iğneden bağımsız ölçer.
