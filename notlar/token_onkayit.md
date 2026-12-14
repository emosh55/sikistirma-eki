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

## Sapmalar ve ara sonuç

**S1 (30 Ekim, sonuçlar görüldükten sonra).** 27. dönem 5. yasama yılının 33 birleşimi indirilemedi. Bu dönemde tutanak bağlantısının biçimi farklı (`.../TbmmWeb/Tutanak20230120/27/5/4/<kimlik>.html`, `/Tam/` yok) ve indirme deseni onu bulamadı. İlk koşu bu yüzden yalnızca 28. dönem 4. yasama yılından **27 belgeyle** yapıldı.
- Düzeltme: `analiz/dogrulama.ipynb` içinde eski biçim için ikinci bir bağlantı deseni eklendi. Analiz kodu, hipotezler, eşikler ve örneklem (SEED 1) değişmedi.
- Raporlama: ön kayıttaki doğrulama seti iki yılı kapsadığı için **birincil sonuç iki yılın birlikte olduğu set**. 28/4'ten gelen 27 belgelik ara sonuç da aşağıda olduğu gibi raporlanır.

**S2 (14 Aralık, sonuçlar görüldükten sonra).** Olumsuzluk etiketi kuralı değişti: zeyrek eşit ekli çözümlemelerde -ma/-me isim-fiillerine (ödeme, açılma) önce olumsuz kip öneriyordu ve ilk öneri alınıyordu; yeni kural eşitlikte olumsuzluksuz, sonra isim-fiilli çözümlemeyi seçer (`deney/ozellik.py`, `analiz/olumsuzluk_duzelt.py`). Ayrıca doğrulama dosyasının sıklık sütunları keşiften sayıldı (bu testler sıklık kullanmıyor). Test kodu, hipotezler ve eşikler değişmedi. Yeni etiketle sonuç `sonuclar/token_dogrulama_duzeltilmis.txt`: beşi yine doğrulandı; doğrulamada H-T2 −0,038 [−0,066, −0,010], H-T3 −0,115 [−0,130, −0,100], H-T4 −0,079, H-T5 −0,050, H-T1 −0,097. Aşağıdaki tablolar kayıttaki (eski) etiketle; ikisi de raporlanır. Ayrıntı: `notlar/ana_altyapi.md` §35.

**Ara sonuç: yalnız 28/4, 27 belge, 4096 bütçe.**

| Hipotez | Fark [%95 GA] | Eksi belge | p (Holm) | Karar |
| --- | --- | --- | --- | --- |
| H-T1 Knorm, ekli | −0,097 [−0,103, −0,092] | 27/27 | 3,7e-08 | doğrulandı |
| H-T2 SnapKV, olumsuzluk | −0,016 [−0,045, 0,014] | 17/27 | 0,17 | zayıf (yön aynı) |
| H-T3 ExpectedAttention, olumsuzluk | −0,049 [−0,069, −0,027] | 22/27 | 0,00024 | doğrulandı |
| H-T4 ExpectedAttention, -den < -e | −0,084 [−0,109, −0,060] | 25/27 | 3,3e-06 | doğrulandı |
| H-T5 SnapKV, -den < -e | −0,049 [−0,080, −0,018] | 19/27 | 0,0089 | doğrulandı |

H-T2'nin etkisi keşiftekinin beşte biri (−0,074 → −0,016). H-T3'ün etkisi yarıdan biraz büyük (−0,084 → −0,049).

## Sonuç (birincil): iki yıl, 48 belge, 4096 bütçe

60 birleşim örneklendi: 27/5'ten 33, 28/4'ten 27. Filtreden geçen 48 belge kaldı (27/5'ten 21, 28/4'ten 27). Çıkarılan 12 belgenin 10'unda oturum başı bulunamadı, 2'si kısaydı. Analiz kodu ön kayıttakiyle aynı.

| Hipotez | Keşif (54 belge) | Doğrulama: fark [%95 GA] | Eksi belge | p (Holm) | Karar |
| --- | --- | --- | --- | --- | --- |
| H-T1 Knorm, ekli | −0,092 | −0,098 [−0,102, −0,094] | 48/48 | 1,8e-14 | doğrulandı |
| H-T2 SnapKV, olumsuzluk | −0,074 | −0,022 [−0,042, −0,001] | 32/48 | 0,017 | doğrulandı, **etki küçüldü** (keşfin %30'u) |
| H-T3 ExpectedAttention, olumsuzluk | −0,084 | −0,052 [−0,066, −0,038] | 44/48 | 5,8e-09 | doğrulandı |
| H-T4 ExpectedAttention, -den < -e | −0,092 | −0,085 [−0,102, −0,067] | 45/48 | 3,9e-11 | doğrulandı |
| H-T5 SnapKV, -den < -e | −0,058 | −0,050 [−0,072, −0,028] | 34/48 | 0,00015 | doğrulandı |

Yalnız 27/5 (21 belge) ayrı bakıldığında da beş hipotez aynı yönde ve Holm sonrası anlamlı.

**Okuma.**
- Ayrılma halinin (-den) yönelme haline (-e) göre daha az tutulması iki dikkat tabanlı yöntemde ve iki ayrı yasama döneminde tekrarlandı. Etki büyüklüğü keşifteki kadar.
- Olumsuzluk ekinin daha az tutulması ExpectedAttention'da sağlam. SnapKV'de de var, ama küçük.
- Knorm ekli token'ların hepsini daha az tutuyor. Bu ek türüne özgü değil, yönteme özgü.
