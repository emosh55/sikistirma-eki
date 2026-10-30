# Token düzeyi doğrulama: ön kayıt

Tarih: 30 Ekim 2026. **Doğrulama belgeleri indirilmeden önce yazıldı.** Bu dosya ile `deney/token_dogrulama.py` aynı commit'te; git geçmişi tarihi kanıtlar. Sonuçlar görüldükten sonra yapılacak her değişiklik bu dosyanın sonuna "sapma" olarak yazılır.

## Neden

Token düzeyi analizde (`analiz/token_ek.ipynb`) 54 belgenin hepsine bakılarak bazı farklar bulundu. Veriye bakarak bulunan bir farkı aynı veride test etmek kanıt sayılmaz. Bu yüzden aynı farklar, hiç bakılmamış yeni belgelerde, önceden sabitlenmiş testlerle sınanır.

## Veri

- **Keşif seti:** TBMM 28. dönem 2. ve 3. yasama yılı, 60 birleşim (SEED 0), filtreden geçen 54 belge.
- **Doğrulama seti:** 27. dönem 5. yasama yılı ve 28. dönem 4. yasama yılı. 60 birleşim, SEED 1, keşifle aynı filtre (`analiz/dogrulama.ipynb`). Keşif setiyle ortak belge yok, çünkü yasama yılları farklı.
- **Ölçüm:** keşifle aynı boru hattı.
  - `deney/token_kayit.py`: ilk 8000 token, soru yok, Qwen3-8B, bütçeler 6144–2048.
  - `deney/ozellik.py`: zeyrek; en az ekli çözümleme seçilir.

## Analiz birimi ve istatistik

- **Dahil edilen token:** kelime token'ı (`tur == kelime`), zeyrek'in çözümleyebildiği kelimeden (`n_analiz > 0`), SnapKV gözlem penceresi (son 64 token) dışında.
- **Belge istatistiği.**
  - Kelime içi sıra tabakaları kullanılır: 0, 1, 2, 3+.
  - Her tabakada fark = odak grubun ortalama tutulma oranı − karşılaştırma grubunun ortalama tutulma oranı.
  - Tabakalar odak grubun token sayısıyla ağırlıklandırılır.
  - Her belgeden tek bir sayı çıkar.
- **Test:** belge farkları üzerinde tek yönlü Wilcoxon işaretli sıra testi (H1: medyan < 0). 5 hipotez için Holm düzeltmesi, α = 0,05.
- **Etki:** belgelerin ortalama farkı ve bootstrap %95 güven aralığı (2000 tekrar, tohum 0).

## Hipotezler (bütçe 4096)

| Hipotez | Yöntem | Odak grup | Karşılaştırma | Beklenen | Keşif sonucu (54 belge) |
| --- | --- | --- | --- | --- | --- |
| H-T1 | Knorm | ek taşıyan token (`ek_var`) | eksiz token | daha az tutulur | −0,092 [−0,096, −0,088], 54/54 belge eksi |
| H-T2 | SnapKV | olumsuzluk eki token'ı | diğer kelime token'ları | daha az tutulur | −0,074 [−0,098, −0,050], 41/54 |
| H-T3 | ExpectedAttention | olumsuzluk eki token'ı | diğer kelime token'ları | daha az tutulur | −0,084 [−0,098, −0,069], 50/54 |
| H-T4 | ExpectedAttention | ayrılma hali (-den) eki token'ı | yönelme hali (-e) eki token'ı | daha az tutulur | −0,092 [−0,106, −0,077], 51/54 |
| H-T5 | SnapKV | ayrılma hali eki token'ı | yönelme hali eki token'ı | daha az tutulur | −0,058 [−0,081, −0,036], 45/54 |

## Karar kuralı

- Holm sonrası p < 0,05 ve fark eksi: **doğrulandı**.
- Fark eksi ama p ≥ 0,05: **zayıf**. Raporda keşif bulgusu olarak kalır.
- Fark artı: **doğrulanmadı**.
- Doğrulanan bir hipotezin etkisi keşiftekinin yarısından küçükse raporda "etki küçüldü" diye belirtilir.

## İkincil (betimsel, test yok)

- Aynı karşılaştırmalar 6144 ve 2048 bütçede.
- Konum (onda bir), kelime uzunluğu ve kelime sıklığıyla kontrol edilmiş regresyon.
- Ek türlerinin (hal, zaman, iyelik, çoğul) ayrı ayrı farkları.

## Sınırlılıklar (önceden bilinen)

- Zeyrek bağlamdan anlam ayırmıyor. Bu ölçüm gürültüsü olarak etkileri küçültür, büyütmez.
- Olumsuzluk ve ayrılma hali token'ları belge başına az (ortalama ~60). Belge istatistiği gürültülü olabilir.
- Tek model (Qwen3-8B), tek bağlam uzunluğu (8K).
