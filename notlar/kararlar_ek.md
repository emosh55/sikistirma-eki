# Kararlara ek (pilottan önce)

Tarih: 29 Ekim 2026. Bu dosya pilot çalıştırılmadan önce yazıldı. `kararlar.md` ile aynı kural geçerli: buradaki okuma kuralları sonuçlara bakılarak değiştirilmez.

## Ek 1: Token bölünmesi ve ölçüm birimi

- Qwen3 tokenizer'ı Türkçe ekleri ayrı token yapmıyor. 40 olumsuzluk fiilinin hiçbirinde "-ma/-me" ayrı token değil (satılmadı → `sat|ılm|ad|ı`). Hal eklerinin çoğu kökün son harfiyle birleşiyor (`fab|rik|aya`).
- Bu yüzden "ek önbellekte tutuldu mu" doğrudan ölçülemiyor. "-ma"yı ayrı ölçecek bir yöntem arayışı bırakıldı: bölünme modelin içinde sabit, sıkıştırma ayarlarıyla değişmiyor.
- Ana ölçüm birimi `fark_tutulan`: çiftin iki sürümünde birbirinden farklı olan token'ların (ayırt edici token'lar) önbellekte tutulma oranı. Karakter tabanlı `kritik_tutulan` karşılaştırma için kaydedilmeye devam eder.
- Bölünme türü analizde özellik olarak kullanılır: `govde_ayni` (kritik kısım dışındaki token'lar iki sürümde aynı mı), `ek_ayri` (kritik kısım ayrı token'da mı), `parca_farki` (token sayısı farkı). Ana sette bu özelliklere göre çift elenmez.
- Not: `token_ek.py`'nin ilk ölçütü ("temiz") 26 Ekim'de sonuçlar görüldükten sonra `govde_ayni` ile değiştirildi. Gerekçe: eski ölçüt olumsuzlukta tanım gereği hiçbir zaman tutamıyordu (olumlu sürümde ek yok, "-ma" eklenince arkasındaki token'lar her zaman değişiyor).

## Ek 2: Pilot çiftleri

- 30 çift, kategori başına 5 "temiz" ve 5 "kirli" olacak şekilde seçildi (`veri/pilot_ciftler.jsonl`).
  - Olumsuzluk ve hal eki: temiz = `govde_ayni` 1.
  - Kök: temiz = iki şehrin token sayısı eşit.
- Gerekçe: Yalnızca temiz çiftlerle pilot en sık kelimeleri (ödendi, imzalandı, onaylandı) dışarıda bırakıyordu ve bölünme etkisi hakkında bir şey söyleyemiyordu.
- Pozitif kontrol için 10 çift: `veri/pozitif_kontrol.jsonl`.

## Ek 3: Hedefli silme kontrolü (zorunlu)

`deney/hedefli_sil.py` tam önbellekten seçilen token'ları elle siler: fark, govde, kelime, fark_sonrasi, igne ve kontrol olarak aynı sayıda rastgele token.

Okuma kuralı:

- Doğruluk sürüm bazında ayrı hesaplanır. Olumsuzlukta karar v1 (olumlu) satırlarından verilir, çünkü model bilgi yokken "olumsuz" demeye yatkın (iğnesiz P(olumlu) ≈ 0) ve v2 doğruluğu silmeden etkilenmeyebilir.
- `fark` silindiğinde doğruluk, `rastgele` silindiğindekinden en az 10 puan düşükse: ayırt edici bilgi bu token'larda duruyor. `fark_tutulan` ana değişken olarak kalır.
- Fark 10 puandan azsa ve `fark_sonrasi` en az 10 puan düşürüyorsa: bilgi sonraki token'lara yayılmış demektir. Analizde ayırt edici token'lardan cümle sonuna kadar olan aralığın tutulma oranı da ölçülür.
- İkisi de düşürmüyorsa `igne` koşuluna bakılır. `igne` de düşürmüyorsa model cevabı iğneden değil yatkınlıktan veriyordur; boru hattı ve soru kalıbı yeniden incelenir.

## Ek 4: Keşif bulguları (karar dayanağı değil)

`deney/model_ayir.py`, 26 Ekim, taslak çiftler, 8K:

- Model kelimeyi kendisi kök ve eklerine ayıramadı; tam önbellekte bile görev başarısız oldu.
- Boşluktaki kelimeyi yazdırma görevinde tam önbellek 43/60, SnapKV 4096 43/60, 2048 35/60, 1024 10/60, StreamingLLM 0/60 (orta konum, beklenen).
- Öbür sürüme kayma 60 cevapta yalnızca bir kez oldu. Serbest cevapta sıkıştırma eki tek başına değil, kelimeyi bütünüyle kaybettiriyor.
- Tek samanlık ve 30 çiftle elde edildi; pilot ve ana deney yerine geçmez.

## Ek 5: İkinci model

Llama-3.1-8B-Instruct ile karşılaştırma pilottan sonra yapılır. Pilot eşikleri yalnızca Qwen3-8B için geçerlidir.
