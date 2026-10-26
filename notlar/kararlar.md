# Kararlar

Tarih: 26 Ekim 2026. Bu dosyadaki eşikler pilottan önce yazıldı. Sonuçlara bakılarak değiştirilmez; bir değişiklik gerekirse gerekçesiyle `notlar/pilot_karari.md` dosyasına yazılır.

## Karar 1: Puanlama

- Seçenekler A/B harfiyle verilir; yalnızca "A" ve "B" token'larının olasılığı karşılaştırılır.
- Her soru iki sırayla sorulur (bir kez A = secenekler[0], bir kez A = secenekler[1]) ve iki sonucun ortalaması alınır.
- Model A/B harflerini görür. Veride ve analizde olumlu = 1, olumsuz = 0 tutulur (`etiket` alanı).
- Qwen3'te düşünme modu kapalı (`enable_thinking=False`); harf token'ı ("A" mı " A" mı) koddan kontrol edilir.

## Karar 2: Şablon sayısı

- Kategori başına 25–30 farklı şablon, bir şablondan en fazla 3–4 çift.
- 30 pilot çifti 30 farklı şablondan yazılır; pilot şablonları ana sete girmez.

## Karar 3: İğnesiz kontrol

- Her çift için bir iğnesiz çalıştırma yapılır: aynı metin, iğne yok, tam önbellek.
- Ana sette çiftlerinin iğnesiz güveni ortalama %90'ı aşan şablonlar, sonuçlara bakılmadan analizden çıkarılır.
- İğnesiz P(olumlu), ana analizde her çift için kontrol değişkeni olarak kullanılır.

## Karar 4: Pilot eşikleri

Eşikler bu sırayla okunur. Bir eşik kalırsa önce onun B planı uygulanır.

| Sıra | Ölçüt | Eşik | Tutmazsa |
| --- | --- | --- | --- |
| 1 | Kayıt doğruluğu (StreamingLLM) | Pencere dışındaki iğnede cevapların en az %90'ı iğnesiz cevapla aynı; pencere içindekinde doğruluk tam önbelleğin en fazla 5 puan altında; 5 elle kontrolün 5'i tutuyor | Boru hattı düzelmeden ilerlenmez; pencere ve token konumu hesabı kontrol edilir, pilot baştan çalıştırılır |
| 2 | Tam önbellekte çift doğruluğu (Türkçe, 8K) | En az 22/30 çift; 19–21 gri bölge | Gri: hataların kategorisine bakılır. Kalırsa sırayla: puanlama kodu, 4K bağlam, Llama-3.1-8B-Instruct |
| 3 | Modelin taraf tutması (iğnesiz) | Ortalama P(olumlu) %30–70 (iki sıralamanın ortalaması); %20–30 ve %70–80 gri | Gri: önsel tercih analize değişken olarak girer. Dışında: soru kalıbı nötrleştirilir, gerekirse bağlamsal kalibrasyon |
| 4 | Tahmin edilebilir şablon (iğnesiz) | %90 güveni aşan şablon 30'da 3'ten az; %80–90 arası izlemeye alınır | 1–2 şablon: nedeni nota yazılır. 3 ve üzeri: samanlık ve soru kalıbı incelenir |
| 5 | Ölçülebilir hata üreten bütçe | SnapKV'de ardışık en az 2 bütçede dönüşüm %10–40, bütçe küçüldükçe artan; rastgele silme SnapKV'den az hata üretmiyor | 128 ve 64 eklenir; sorunun sıkıştırmada görünüp görünmediğine bakılır; gerekirse soru yeniden ifade edilir |

Pozitif kontrol: 10 çiftin iğnesi bir de son konuma (%80–90) konur ve yalnızca StreamingLLM ile 5 bütçede çalıştırılır (100 çalıştırma). Pilot toplamı yaklaşık 1.090 çalıştırma.

Pilottan önce bakılacak: `deney/smoke.py` soruyu sıkıştırmadan önce metne ekliyor mu? Ekliyorsa SnapKV soruyu görerek iğneyi seçiyor demektir; ana deneyde soru sıkıştırmadan sonra verilmeli.

Gerekçeler ve karar ağacı: https://claude.ai/artifact/XMND2trvXLCcUpE7KTMkzi

## Karar 5: Dosya formatı

`veri/pilot_ciftler.jsonl`, her satır bir soru; bir çiftin v1 ve v2 sürümleri iki ayrı satır.

| Alan | Örnek | Açıklama |
| --- | --- | --- |
| cift_id | olm-007 | Çiftin numarası; v1 ve v2 aynı numarayı taşır |
| sablon_id | olm-s07 | Hangi kalıptan üretildiği |
| kategori | olumsuzluk | olumsuzluk, hal_eki ya da kok |
| surum | v2 | v1 ya da v2 (cevap harfleri A/B ile karışmasın diye) |
| igne | Fatura mart ayında ödenmedi. | Metne gizlenecek cümle |
| soru | Fatura mart ayında ödendi mi, ödenmedi mi? | Harfsiz hâli; A/B'yi betik ekler |
| secenekler | ["ödendi", "ödenmedi"] | İki seçenek; sıralamayı betik değiştirir |
| dogru | ödenmedi | Bu sürümün doğru cevabı |
| etiket | 0 | Doğru cevap secenekler[0] ise 1, değilse 0 (olumsuzlukta olumlu = 1, olumsuz = 0) |
| kritik_aralik | [23, 25] | Kritik ekin iğne cümlesindeki yeri: igne[23:25] = "me". Olumlu sürümde boş |
| belge_id | tbmm-ornek-01 | Samanlığın geldiği birleşim |
| konum | orta | bas, orta ya da son |
| bolum | pilot | pilot, egitim, gelistirme ya da test |
| dil | tr | tr ya da en |

Örnek satır:

```json
{"cift_id": "olm-007", "sablon_id": "olm-s07", "kategori": "olumsuzluk", "surum": "v2", "igne": "Fatura mart ayında ödenmedi.", "soru": "Fatura mart ayında ödendi mi, ödenmedi mi?", "secenekler": ["ödendi", "ödenmedi"], "dogru": "ödenmedi", "etiket": 0, "kritik_aralik": [23, 25], "belge_id": "tbmm-ornek-01", "konum": "orta", "bolum": "pilot", "dil": "tr"}
```
