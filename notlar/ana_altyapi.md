# Ana deney altyapısı: kararlar ve dayanakları

Tarih: 30 Ekim 2026. Bu not `deney/ana.py`, `analiz/k2_esdegerlik.ipynb`, `deney/cift_uret.py` ve `veri/sablon_taslak.jsonl` ile birlikte yazıldı. Her kararın yanında neye dayandığı var: kvpress kaynak kodu, literatür ya da bizim pilot sonucumuz. Ana deney koşmadan önce bu kararlar ön kayda (`notlar/ana_deney_kayit.md`, H3) aktarılır.

## 1. Tek ön doldurma neden doğru? (kvpress 0.5.5 kaynak kodu)

Pilotta her (yöntem, bütçe) için 8K'lık metin baştan okunuyordu. `ana.py` metni bir kez okuyor. Bunun doğru olması için kvpress'in iki şeyi böyle yapması gerekiyordu. Kaynak kodu okundu, ikisi de doğru:

1. **Budama, katmanın dikkati hesaplandıktan sonra.** `BasePress.forward_hook` dikkat katmanının ileri geçişinden sonra çalışıyor. O katmanın dikkati tam önbellekle hesaplanmış oluyor, sonra yalnız o katmanın önbelleği budanıyor. Sonraki katmana giden gizli durum budamadan etkilenmiyor. Yani ön doldurmadaki bütün gizli durumlar ve her yöntemin verdiği puanlar, sıkıştırma olsa da olmasa da aynı.
2. **Budama = puan → en yüksek k → seçme.** `ScorerPress.compress`: `score()` → `topk(compute_n_kept(...))` → anahtar ve değerlere `gather`. `ana.py` her (yöntem, bütçe) için kvpress'in kendi press nesnesinin `score()`'unu çağırıyor, aynı `topk`'ı alıyor ve tam önbellekten aynı `gather`'ı yapıyor.

Yöntemlere özel ayrıntılar (hepsi koda yansıdı):

| Yöntem | Kaynak kodda gördüğümüz | Sonuç |
| --- | --- | --- |
| SnapKV | Son 64 token (gözlem penceresi) en yüksek puanla doldurulup hep tutuluyor. Puanlar bf16 | Bütçenin 64'ü pencereye gidiyor. bf16'da eşit puanlar çok, bu yüzden `topk` her bütçe için ayrı alınıyor (büyük bütçenin ilk k'sı alınmıyor) |
| ExpectedAttention | İlk 4 token (sink) hep tutuluyor. Puan, bağlamdaki sorgu (query) vektörlerinin ortalama ve kovaryansından; bütçeye bağlı değil | Kontrol: K2 bölüm 3 |
| Knorm | Puan float32 (0.5.5'te bf16 eşitlik sorunu düzeltilmiş) | Eşitlik kırılması `topk`'a kalmıyor |
| StreamingLLM | Puan bütçeye bağlı: ilk 4 + son (bütçe − 4) token | Her bütçe için ayrı `score()` çağrılıyor |

**Kanıt:** varsayım kaynak kodundan çıkarıldı, ama K2 notebook'u bunu deneyle sınıyor: 20 bağlamda, 4 yöntem × 3 bütçe için `ana.py`'nin önbelleği ile kvpress'in kendi budadığı önbellek bit bit karşılaştırılıyor. Geçme ölçütü README'deki gibi: aynı ya da olasılıklar 0,001 içinde. Bit düzeyinde aynı çıkmasını bekliyoruz.

**Kazanç:** pilotta bağlam başına 12 koşul × ~1 sn ön doldurma vardı. Şimdi 1 ön doldurma. K2 gerçek hızlanmayı ölçecek.

## 2. Soru biçimi: üç seçenek, 6 sıra (README'de 4 sıra yazıyordu)

**Karar A1.** A/B/C'nin 3! = 6 sırasının hepsi sorulur. Her sırada A+B+C olasılığı 1'e bölünüp seçeneklere dağıtılır, 6 sıranın ortalaması alınır.

**Neden.** Zheng ve ark. (ICLR 2024) çoktan seçmeli soruda modellerin belli harfleri ("A") tercih ettiğini ve bunun asıl kaynağının harf token'ına önsel yatkınlık olduğunu gösterdi. Bütün sıraların ortalaması bu yatkınlığı götürüyor. README'deki 4 sıralı plan ([s0, s1, YOK], [s1, s0, YOK], [YOK, s0, s1], [YOK, s1, s0]) dengeli değil: "yok" hiç B'de durmuyor. Basit bir sınama:

| Model hep "A" diyorsa (A=0,9, B=0,05, C=0,05) | p_doğru | p_karşı | p_yok |
| --- | --- | --- | --- |
| 4 sıra | 0,26 | 0,26 | **0,48** |
| 6 sıra | 0,33 | 0,33 | 0,33 |

4 sırada harf yatkınlığı yapay bir "yok" cevabına dönüşüyor. Bizim ana bağımlı değişkenimiz tam olarak bu ayrım (doğru / karşı / yok). 6 sıra, 4 sıraya göre %50 daha fazla soru demek. Sorular kısa (~50 token), ön doldurmanın yanında ucuz. Süre K2'de ölçülür. İlk iki sıra pilottakiyle (`uc_secenek.py`) aynı. `--siralar 4` ve `--siralar 2` seçenekleri karşılaştırma için duruyor. Sıra başına sonuç `p_siralar` sütununda, yani konum yatkınlığı sonradan da incelenebilir.

**"Metinde bu bilgi yok" seçeneği.** Tam ve ark. (2025) "hiçbiri" seçeneği doğru olduğunda 28 modelin doğruluğunun %30–50 düştüğünü gösterdi. OneRuler (Kim ve ark. 2025) ise "yok" seçeneği eklenince modellerin bunu gereğinden sık seçtiğini buldu. İki yönde de yanlılık olabildiği için C'nin etkisini iki kontrolle ölçüyoruz: iğnesiz koşulda doğru cevap "yok" (pilotta 30/30 yok), tam önbellekte doğru cevap iğnedeki seçenek. Bu iki koşul her çift için ana veride var.

**Harf olasılığı ile modelin yazdığı cevap.** Wang ve ark. (ACL Findings 2024) talimatla eğitilmiş modellerde ilk token olasılığının yazılan cevapla her zaman örtüşmediğini gösterdi (küçük modellerde %60'a varan uyumsuzluk; kısıtlı talimatla azalıyor). Bizim talimatımız kısıtlı ("Yalnızca A, B ya da C harfiyle cevap ver") ve düşünme kapalı. Yine de `ana.py --serbest N` her koşulda modelin cevabını da yazdırıyor. K2 kuru çalışmasında uyum ölçülür, ana deneyde ızgaranın ~%10'unda (README H4, R13).

## 3. Soru sıkıştırmadan sonra (D9'u destekleyen yeni çalışma)

Luo ve ark. (2026, "How Query Visibility Changes KV-Cache Compression Rankings") kvpress 0.5.4 ile aynı bütçede soru önce / soru sonra kurulumlarını karşılaştırdı:
- Soru sonra verildiğinde SnapKV en çok düşen yöntem (+0,198 fark) ve "baştaki ve son token'ları tut" taban çizgisinin altına iniyor.
- ExpectedAttention'ın düşüşü küçük (+0,024).
- Dikkat arka ucu (eager / sdpa) sonuçları −0,22 kaydırabiliyor.

Bizim pilot bulgumuzla aynı yönde (D9: soru önce verilince 512'de bile hata yok). İki sonuç çıkardık:
- **Karar A2.** Her satıra dikkat arka ucu (`dikkat` sütunu: `sdpa` / `eager`) yazılır. Bütün koşular aynı arka uçla yapılır, K2 de aynı arka uçla.
- Soru sonra kurulumu (bağlam önbelleğinin tekrar kullanıldığı gerçek senaryo; KVzip, Kim ve ark. 2025) ana kurulum olarak kalır. Soru önce, D9'daki gibi kontrol: `ana.py --soru-once --butceler 512,256,128`.

## 4. Kayıt ve tekrar üretilebilirlik

- **Karar A3.** Her satıra kvpress, transformers ve torch sürümü, dikkat arka ucu ve git commit kimliği yazılır. `deney/` klasöründe commit'lenmemiş değişiklik varsa commit'in sonuna `+degisik` eklenir. Her koşu ayrıca `<cikti>.meta.json` dosyasına bütün argümanlarla ve GPU adıyla eklenir.
- Kaldığı yerden devam: anahtar (çift, sürüm, konum, bölme, soru yeri, yöntem, bütçe).

## 5. Ölçülen tutulma oranları

Hepsi 36 katman × 8 kafa ortalaması. Ana analizde hangisinin "ek kaybını" en iyi açıkladığına bakılacak (README H-2).

| Sütun | Ne | Neden |
| --- | --- | --- |
| `igne_tutulan` | iğne cümlesinin bütün token'ları | iğne kaybı ("yok") |
| `kelime_tutulan` | cevabı taşıyan kelime | kelime düzeyi kayıp |
| `ek_tutulan` | gövde dışındaki kısım (gövde şablonda veriliyor; yoksa iki seçeneğin ortak öneki) | ekin kendisi |
| `fark_tutulan` | iki sürümü ayıran token'lar (pilottakiyle aynı tanım) | pilotla karşılaştırma |
| `fark_sonrasi_tutulan` | fark'ın başından cümle sonuna (D7, `hedefli_sil.py` ile aynı) | pilot hedefli silmede bilgi sonraki token'lara yayılıyordu |
| `sonrasi_tutulan` | yalnız fark'tan sonraki token'lar | yayılma etkisini ekten ayırmak |
| `fark_tam_tutulan` | fark token'larının hepsinin tutulduğu katman × kafa payı | kısmi tutmayı ayırmak |
| `fark_katman` | katman başına fark tutulması (36 sayı) | madencilikte katman profili |

Ek olarak `log_p_igne` ve `log_p_kelime`: modelin iğneyi ne kadar beklenmedik bulduğu. Ön doldurmanın çıktısından hesaplanıyor, ek süre yok. Bölmeler arası karşılaştırmada ve madencilikte özellik olarak kullanılacak.

## 6. Şablonlar (taslak)

`veri/sablon_taslak.jsonl`: 67 şablon. `python deney/cift_uret.py` ile 201 çift üretiliyor (`veri/ana_ciftler_taslak.jsonl`). Gözden geçirme tablosu: `veri/sablon_kontrol.csv`.

**Ekleri elle değil kod yazıyor.** Ünlü uyumu, kaynaştırma (-ya/-ye), ünsüz benzeşmesi (-dan/-tan), olumsuzluk ve zaman ekleri `cift_uret.py`'de. Böylece yazım hatası olmuyor ve ses değişkenleri planlı dağılıyor. Üretilen her kelime zeyrek ile çözümlenip beklenen ekin (Dat, Abl, Loc, Neg, Past, Narr, Fut, Prog1, Aor, With, Without) orada olduğu denetleniyor: 201/201 tamam. Ünsüz yumuşaması olan kelimeler (kitap → kitaba) kod tarafından reddediliyor; gövde değişince "tek fark" bozulur.

**Dağılım:**

| Kategori | Ek türü | Şablon | Çift | Not |
| --- | --- | --- | --- | --- |
| hal_eki | -e / -den | 18 | 54 | fiilin olağan yönü dengeli: 6 hedef (gönderildi...), 6 kaynak (alındı...), 6 nötr (taşındı...) |
| hal_eki | -de / -den | 6 | 18 | bulunma / ayrılma (gişede / gişeden satıldı) |
| hal_eki | -e / -de | 6 | 18 | yönelme / bulunma (garaja / garajda park edildi) |
| olumsuzluk | -di / -medi | 6 | 18 | |
| olumsuzluk | -miş / -memiş | 5 | 15 | |
| olumsuzluk | -ecek / -meyecek | 5 | 15 | |
| olumsuzluk | -iyor / -miyor | 5 | 15 | |
| olumsuzluk | -ir / -mez | 4 | 12 | olumsuzda ek araya girmiyor, değişiyor |
| olumsuzluk | değil | 4 | 12 | ek değil ayrı kelime: Türkçe içinde ek / kelime karşılaştırması (H-5'in Türkçe içi karşılığı) |
| yokluk_eki | -li / -siz | 8 | 24 | isteğe bağlı küçük kategori (yapım eki, olumsuzluğa benzer anlam) |

Hal ekinde ses değişkenleri: -a/-e/-ya/-ye ve -da/-de/-ta/-te, -dan/-den/-tan/-ten'in hepsi var (ayrıntı: `cift_uret.py` çıktısındaki "ses" satırı).

**Bilerek dışarıda bırakılanlar:**
- **-i / -e** (README'de vardı): aynı fiille iki hâlin de doğal olduğu çift neredeyse yok ("raporu baktı" olmuyor). Fiil değişirse tek fark bozulur.
- **Kök kategorisi:** ekip arkadaşının planında (4. gün). Taslak yalnız hal eki, olumsuzluk ve -li/-siz.
- Pilot şablonları (Karar 2): aynı cümleler kullanılmadı. Bazı fiiller ortak (taşındı, gönderildi), cümleler farklı.

**Gözden geçirme (Emre ve ekip arkadaşı).** `veri/sablon_kontrol.csv` Excel'de açılır. Her satırda v1, v2 ve soru var. `dogal_mi` sütununa E/H, gerekirse `not`'a kısa açıklama. Özellikle bakılacaklar:
1. İki sürüm de doğal Türkçe mi? (ör. "Yakıt istasyona temin edildi" sınırda olabilir)
2. Fiilin olağan yönü (`fiil_yonu`: e / den / notr) doğru mu? Bu, -den → -e kaymasını açıklayan özellik olacak. Pilotta 13 hatanın çoğu "gönderildi / getirildi" fiillerindeydi.
3. Soru iki seçeneği de doğal soruyor mu?

Düzeltme `veri/sablon_taslak.jsonl`'da yapılır ve `cift_uret.py` yeniden çalıştırılır. Belge ataması Korkut'ta: `python deney/cift_uret.py --belge-ata` (seçenek kelimeleri ve gövde samanlıkta geçmeyen bir belge seçer).

**Bölümler.** Şablonlar kategori × ek türü × fiil yönü grubu içinde eğitim / geliştirme / test olarak ayrıldı (~%60/20/20, tohum 0). Bir şablonun üç çifti hep aynı bölümde.

**Soru ile iğne arasındaki sözcük örtüşmesi.** Sorular iğnenin kelimelerini tekrar ediyor. NoLiMa (Modarressi ve ark. 2025) böyle birebir örtüşmenin bulmayı kolaylaştırdığını gösterdi. Bizim için bu istenen bir şey: model cümleyi bulsun, belirsizlik yalnız ekte kalsın. Raporda sınırlılık olarak yazılacak. "Doğal iğne" deneyi (H6) bunu kısmen dengeler.

## 7. Sıradaki adımlar

1. ~~Emre Korkut'ta `analiz/k2_esdegerlik.ipynb`'yi çalıştırır.~~ Yapıldı, bkz. bölüm 8.
2. `analiz/soru_sirasi.ipynb` (~5 dk): A4'ün etkisini ölçer.
3. Şablon gözden geçirme (Emre + Mert), sonra `--belge-ata`.
4. H3: ana deney ön kaydı. Bu nottaki A1–A4 ve şablon kuralları oraya taşınır.

## 8. K2 sonucu ve kuru çalışmanın gösterdiği yatkınlık (30 Ekim)

**K2 geçti.** 20 bağlam × 4 yöntem × 3 bütçe = 240 koşulun 240'ında `ana.py`'nin budanmış önbelleği kvpress'inkiyle bit düzeyinde aynı; olasılık farkı 0. Soru önce kipi de (5 bağlam, SnapKV 512) aynı. Hızlanma 3,3 kat (bağlam başına 4,9 sn'ye 16,5 sn). Beş elle kontrolün beşi tuttu. Sürümler: kvpress 0.5.5, transformers 5.2.0, torch 2.14.1, sdpa.

**Kuru çalışma** (`sonuclar/k2/kuru.csv`, 20 bağlam, soru sonra):

| Yöntem | doğru | karşı | yok | en yüksek p < 0,5 |
| --- | --- | --- | --- | --- |
| tam | 18 | 0 | 2 (kok-001, bilinen) | %0 |
| SnapKV | 57 | 5 | 58 | %2 |
| ExpectedAttention | 51 | 5 | 64 | %0 |
| Knorm | 74 | 43 | 3 | **%42** |

Serbest cevap ile harf olasılığı 380 satırda %100 uyumlu (Wang ve ark. 2024'ün uyardığı uyumsuzluk bizim kısıtlı talimatımızda yok).

**Bulgu 1: önce anılan seçenek yatkınlığı.** "Karşı" cevaplar neredeyse hep soruda **önce anılan** seçenek (`secenekler[0]`):

| Yöntem | Kategori | karşı = önce anılan | karşı = sonra anılan |
| --- | --- | --- | --- |
| Knorm | hal | 19 | 1 |
| Knorm | kök (kontrol) | 11 | 1 |
| Knorm | olumsuzluk | 8 | 3 |
| SnapKV + ExpectedAttention | hal | 7 | 0 |
| SnapKV + ExpectedAttention | olumsuzluk | 0 | 3 |

Kökte ek aynı olduğu için oradaki 11/12 ek kaybıyla açıklanamaz. Tam önbellekte bile hal ekinde v2 satırlarının `p_karsi`'si 0,27 (v1'de 0,04). 6 harf sırası bunu dengelemiyordu, çünkü harfler dönse de soru metni ("depoya mı yapıldı, depodan mı?") hep "-e"yi önce anıyordu. **Pilottaki "-den → -e" yönü bununla karışık.** Olumsuzlukta karşı cevaplar "ödenmedi" yönünde (sonra anılan); bu, A/B'de gördüğümüz olumsuzluk yatkınlığıyla tutarlı.

Token düzeyi bulgu (H-T4, H-T5: "-den" token'ları "-e" token'larından daha az tutuluyor) bundan etkilenmez: orada soru yok.

**Karar A4.** Soru metni iki kelime sırasıyla sorulur (`ana.py --soru-sirasi 2`, varsayılan): "depoya mı yapıldı, depodan mı?" ve "depodan mı yapıldı, depoya mı?". Soru eki kelimeyle birlikte taşınır (`soru_ters`). 2 kalıp × 6 harf sırası = 12 soru, ortalama alınır; kalıp başına sonuç `p_soru_sira` sütununda. Dayanak: Zheng ve ark. (2024) yatkınlığı permütasyonla gidermeyi önerir; bizim durumda seçeneklerin soru metnindeki sırası da permütasyona girmeli. Bedel: soru adımı iki katı, ana deneyin Türkçe Qwen kısmı ~4,5 saat (tahmin).

**Bulgu 2: Knorm kararsız.** Knorm satırlarının %42'sinde hiçbir cevap 0,5'i geçmiyor. Sıra başına bakınca model her sırada başka bir harfe güvenle gidiyor: bilgi gitmiş, ama "yok" yerine harfe göre cevap veriyor. Bu satırlarda en yüksek olasılığa göre verilen "karşı" etiketi gürültü. Ön kayda önerilen kural: en yüksek olasılık 0,5'in altındaysa cevap türü "kararsız" sayılır; ana analizler bir de sürekli ölçüyle (`p_karsi`, `p_yok`) tekrarlanır.

## Kaynaklar

- Zheng, Zhou, Meng, Zhou, Huang (2024). *Large Language Models Are Not Robust Multiple Choice Selectors.* ICLR 2024. https://arxiv.org/abs/2309.03882
- Wang ve ark. (2024). *"My Answer is C": First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models.* Findings of ACL 2024. https://arxiv.org/abs/2402.14499
- Tam, Wu, Lin, Chen (2025). *None of the Above, Less of the Right: Parallel Patterns between Humans and LLMs on Multi-Choice Questions Answering.* Findings of ACL 2025. https://arxiv.org/abs/2503.01550
- Kim ve ark. (2025). *One ruler to measure them all: Benchmarking multilingual long-context language models* (OneRuler). https://arxiv.org/abs/2503.01996
- Luo, Liang, Liang, Xuan (2026). *How Query Visibility Changes KV-Cache Compression Rankings: A Matched-Budget Audit.* https://arxiv.org/abs/2607.11942
- Kim ve ark. (2025). *KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction.* NeurIPS 2025. https://arxiv.org/abs/2505.23416
- Li ve ark. (2024). *SnapKV: LLM Knows What You are Looking for Before Generation.* NeurIPS 2024. https://arxiv.org/abs/2404.14469
- Devoto, Zhao, Scardapane, Minervini (2024). *A Simple and Effective L2 Norm-Based Strategy for KV Cache Compression.* EMNLP 2024. https://arxiv.org/abs/2406.11430
- Devoto, Jeblick, Jégou (2025). *Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution.* https://arxiv.org/abs/2510.00636 (kvpress kütüphanesi de bu çalışmada tanıtılıyor)
- Xiao ve ark. (2024). *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM). ICLR 2024. https://arxiv.org/abs/2309.17453
- Modarressi ve ark. (2025). *NoLiMa: Long-Context Evaluation Beyond Literal Matching.* ICML 2025. https://arxiv.org/abs/2502.05167
- Chen, Geh, Grover ve ark. (2026). *The Pitfalls of KV Cache Compression.* ACL 2026. https://arxiv.org/abs/2510.00231
- Kaynak kodu: kvpress 0.5.5 (`presses/base_press.py`, `scorer_press.py`, `snapkv_press.py`, `knorm_press.py`, `expected_attention_press.py`, `streaming_llm_press.py`, `utils.py`)

## 9. Soru sırası kontrolünün sonucu (2 Kasım)

`analiz/soru_sirasi.ipynb`, aynı 20 bağlam, 12 soru (2 kelime sırası × 6 harf sırası). Sonuç: `sonuclar/k2/sira.csv`.

**Önce anılan seçenek yatkınlığı gerçek.** `kayma` = bir seçeneğin soruda önce anıldığındaki olasılığı ile sonra anıldığındaki olasılığı arasındaki fark (iki seçeneğin ortalaması):

| Yöntem | hal | kök | olumsuzluk |
| --- | --- | --- | --- |
| tam önbellek | **0,24** | 0,00 | 0,00 |
| SnapKV | 0,17 | 0,01 | 0,03 |
| ExpectedAttention | 0,20 | 0,05 | 0,02 |
| Knorm | 0,28 | 0,22 | 0,02 |

- **Hal ekinde tam önbellekte bile var.** hal-003 v1'de iğne "-e", soru "-den"i önce anınca model %97 "-den" diyor. Olumsuzlukta ve kökte tam önbellekte kayma yok. Yani hal eki sorusunu model sıkıştırma olmadan da tam okuyamıyor; seçeneklerden önce anılana yaslanıyor.
- **İki sıra dengelenince hal ekinde yön kalmıyor.** Dengeli ortalamada tam önbellekte p("-e" | doğru "-den") 0,15, p("-den" | doğru "-e") 0,25. SnapKV 5120–7168'de 0,20 ve 0,19. Pilottaki "-den → -e" yönü, "-e"nin hep önce anılmasından geliyordu.
- **Sıkıştırma hal ekinde tam önbelleğin üstüne karşı eklemiyor.** Dengeli p_karşı: tam 0,20, SnapKV 5120–7168 0,20, ExpectedAttention 0,22. "Karşı" cevap sayısı SnapKV'de 3'ten 1'e, ExpectedAttention'da 4'ten 1'e düştü.
- **Knorm** satırlarının %44'ünde en yüksek olasılık 0,5'in altında; p_karşı kök kontrolünde de ~0,3–0,4. Bilgi yokken harfe ve sıraya göre cevap veriyor.

**Sonuçlar ve yapılacaklar.**
1. Bugünkü kelime seçenekli soru hal ekinde yetersiz. Tam cümle seçenekli biçim (`ana.py --soru-bicimi cumle`) `analiz/soru_bicimi.ipynb`'de 30 pilot çiftiyle karşılaştırılıyor. Hangisi tam önbellekte hal ekinde ≥ %90 ve yatkınlıksız çıkarsa ana deney onunla yapılır.
2. Ana analizde sıkıştırmanın etkisi **aynı bağlamın tam önbellek sonucuna göre** ölçülür (`d_karsi` = p_karşı − tam önbellekteki p_karşı). Tam önbellekteki karışıklık sorunun, sıkıştırmanın değil. Ön kayda girer.
3. **Knorm iğne ızgarasında kalır (Emre, 2 Kasım).** Davranışı başlı başına bir bulgu: SnapKV ve ExpectedAttention'da bilgi gidince model "yok" diyor; Knorm'da "yok" demeden harfe ve soru sırasına göre tahmin ediyor (emin görünen yanlış cevap). Knorm ayrı raporlanır. En yüksek olasılık < 0,5 olan cevaplar "kararsız" türüne girer, "karşı" sayılmaz. Birincil sürekli ölçü ayırt edilebilirlik (GPT değerlendirmesi): çift başına log(p_v1 / p_v2) farkı.
4. Başlıktaki soruya bugünkü cevap: iğne düzeyinde sıkıştırma eki seçerek silmiyor, cümleyi bütünüyle siliyor. Biçimbilimin tutulmayı etkilediği bulgusu token düzeyinde (H-T1–H-T5, ön kayıtlı) duruyor.

## 10. Soru biçimi: tam cümle seçenekler (2 Kasım)

`analiz/soru_bicimi.ipynb`, 30 pilot çifti, 60 bağlam, temiz TBMM belgeleri. Sonuçlar: `sonuclar/soru_bicimi_kelime.csv`, `sonuclar/soru_bicimi_cumle.csv`.

| Biçim | Soru | Seçenekler |
| --- | --- | --- |
| kelime | Sevkiyat depoya mı yapıldı, depodan mı? (+ ters sırası, 12 soru) | depoya / depodan / yok |
| cümle | Metne göre aşağıdakilerden hangisi doğru? (6 soru) | Sevkiyat depoya yapıldı. / Sevkiyat depodan yapıldı. / yok |

**Tam önbellek** (her kategoride 20 bağlam):

| Kategori | kelime: doğru, p_dogru | cümle: doğru, p_dogru |
| --- | --- | --- |
| hal eki | 19/20, 0,76 | **20/20, 0,94** |
| olumsuzluk | 18/20, 0,88 | **20/20, 0,95** |
| kök | 15/20, 0,72 | 18/20, 0,86 (kok-001, kok-005, kok-008 bilinen sorunlu çiftler) |

İğnesiz: iki biçimde de 30/30 "yok".

**Ayırt edilebilirlik ve eğilim** (GPT değerlendirmesindeki öneri). Her çift ve koşul için L = log(p(secenekler[0]) / p(secenekler[1])). `ayrim` = L(v1) − L(v2): model iki sürümü ne kadar ayırıyor. `egilim` = (L(v1) + L(v2)) / 2: ikisi birden hangi tarafa kayıyor (+ = "-e" / olumlu). Medyanlar:

| | hal ayrım | hal eğilim | olumsuzluk ayrım | olumsuzluk eğilim |
| --- | --- | --- | --- | --- |
| tam, kelime | 3,1 | −0,4 | 11,6 | **−2,4** |
| tam, cümle | **12,9** | 0,1 | **18,4** | 0,0 |
| SnapKV 5120–7168, cümle | 10,1 | 1,2 | 14,8 | −0,6 |
| ExpectedAttention 5120–7168, cümle | 9,4 | 0,8 | 12,2 | −0,6 |
| SnapKV 4096, cümle | 1,2 | 0,9 | 5,1 | −3,3 |

Cümle biçiminde tam önbellekte eğilim sıfır ve ayrım 3–4 kat büyük. Kelime biçimi olumsuzlukta bile tam önbellekte "olumsuz" tarafa eğikti.

**Sıkıştırma altında, cümle biçimi** (soru sırası karıştırıcısı yok):
- Hal ekinde p_karşı: v2'de (doğru "-den") tam 0,08 → 5120–7168'de 0,13–0,15; v1'de (doğru "-e") 0,03 → 0,04–0,05. Yani "-den → -e" yönünde küçük bir asimetri soru sırası olmadan da görünüyor. Ama "karşı" cevap yalnızca 1 satır (hal-010 v2, SnapKV 6144). 10 çift; keşif.
- Olumsuzlukta p_karşı: v1'de (doğru "ödendi") tam 0,04 → ExpectedAttention 5120–7168'de 0,16; v2'de ~0. "Karşı" cevap 6 satır, 4 çift, hepsi v1 → "olumsuz". Bilgi azalınca model olumsuzluğa kayıyor (pilottaki A/B yatkınlığıyla tutarlı; GPT'nin dediği gibi "bilgi kaybı modeli varsayılan cevaba itebilir").
- Kökte karşı: 0.
- "Karşı" üreten benzersiz çift: 5.

**Karar A5.** Ana deney cümle biçimiyle yapılır (`ana.py --soru-bicimi cumle`, varsayılan). Gerekçe: tam önbellekte hal eki ve olumsuzlukta ≥ %90 (K3 ölçütü), soru sırası yatkınlığı yapısal olarak yok, eğilim sıfır, 6 soru yettiği için bağlam başına 4,1 sn (kelime biçiminde 6,4 sn). Kelime biçimi sonuçları pilot / keşif bölümünde kalır.

**Sınırlılık.** Seçenekler iğne cümlesini aynen tekrar ediyor (NoLiMa: birebir örtüşme bulmayı kolaylaştırır). Bu, modelin cümleyi bulmasını kolaylaştırır ve belirsizliği eke bırakır; istediğimiz şey bu. Ama sonuçlar "seçenekler metindeki cümleyle örtüştüğünde" diye sınırlanır.

**Birincil ölçüler (ön kayda):** `ayrim` (sürekli, birincil), cevap türü (doğru / karşı / yok / kararsız), `d_karsi` (tam önbelleğe göre). Raporlarda hata üreten benzersiz çift ve şablon sayısı verilir.

## 11. K3 ön izleme: taslak çiftler tam önbellekte (2 Kasım)

`analiz/k3_onizleme.ipynb`, `sonuclar/k3_onizleme.csv`. Eğitim + geliştirme, 162 çift, orta konum, cümle biçimi, tam önbellek ve iğnesiz. Bağlam başına 1,4 sn.

Belge ataması: eğitim 123 çift / 54 belge, geliştirme 39 / 33, test 39 / 39 (doğrulama belgeleri).

| Ek türü | Çift | Ayrım medyanı (tam) | Ayrım < 4,4 |
| --- | --- | --- | --- |
| hal e/den | 45 | 9,3 | 11 |
| hal de/den | 15 | 2,6 | 11 |
| hal e/de | 15 | 2,7 | 10 |
| olumsuzluk (hepsi) | 69 | 17,7 | 0 |
| yokluk -li/-siz | 18 | 18,4 | 0 |

- Cevap türüne bakınca sorun görünmüyor (hal 145/150 bağlam "doğru"), ama olasılıklar zayıf: hal ekinde p_doğru ortalaması 0,69–0,85, olumsuzlukta 0,87–1,00.
- **Neden:** zayıf hal satırlarında model iki cümleyi ayıramıyor ve **önce yazılan cümleyi** seçiyor (doğru cümle önce yazılınca p 0,92, sonra yazılınca 0,27). 6 sıranın ortalaması bunu dengeleyip ~0,6 veriyor.
- **de/den ve e/de çiftlerinin çoğu neredeyse eş anlamlı:** "Duyuru sitede / siteden yayınlandı", "Çadırlar sahile / sahilde kuruldu", "Kriz bakanlıkta / bakanlıktan yönetildi". İki cümle aynı olayı anlatıyor; model tam önbellekte bile ayırmıyor. Bu şablonlar biçim farkını ölçüyor ama anlam farkını ölçmüyor. Doğallık gözden geçirmesi bunu yakalamaz (cümleler doğal).
- e/den'de zayıf olanlar da yön belirsiz fiiller: "temin edildi", "satın alındı", "devredildi", "çekildi", "nakledildi" (ambar). Net yönlü fiiller (gönderildi, taşındı, yollandı, götürüldü, tahliye edildi) iyi.
- İğnesiz: 152/162 "yok"; P(doğru) > 0,9 olan şablon yok.

**Karar (Emre, 2 Kasım):** K3'e ayırt etme şartı eklenir (tam önbellekte çiftin `ayrim` ≥ 4,4, yani iki sürüm de ~%90 ayrılıyor). de/den ve e/de hipotez testinden çıkar, betimsel raporlanır ("anlamca yakın ek çiftleri"). Hal eki için net yönlü fiillerle yeni e/den şablonları yazılır; test bölümünde hal eki ≥ 30 çift hedeflenir.

**2. parti sonucu (k3_parti2, 36 eğitim + geliştirme çifti):** ayrım medyanı 7,6 (1. parti -e/-den 9,3); ayrım < 4,4 olan 7/36 (1. partide 11/45). Yönü net fiil de tek başına yetmiyor: "Seyirciler sahaya / sahadan koştu" 0,2, "Mahkûmlar avluya / avludan çıktı" 0,4. Ama en iyiler de burada: "göç etti" 16,6–17,7, "kaydırıldı" 10,3–15,9. Toplamda -e/-den çiftlerinin ~%78'i ayırt etme şartını geçiyor; testte 45 çiftten ~35 kalması beklenir.

**Doğallık gözden geçirmesi (Emre 1–100, Mert 101–201; `veri/sablon_kontrol.xlsx`):** 172 E, 29 H.
- **Çıkarılan 16 çift** (düzeltmesi zor): -e/-den 10 (ana-hal-007, 024, 025–027 "satın alındı" şablonunun tamamı, 030, 031, 040, 042, 046), -e/-de 6 (081, 083, 084, 087, 088, 089). Şablon dosyasında `cikar` ile işaretli; `cift_uret.py` yazmaz ama kimlik ve belge sırası değişmez.
- **Düzeltilen 13 çift** (notlara göre): ana-olm-044, 045 (zarf "bu yıl", "bu kez"), 052 ("depo olarak"), 066 ("Harç ücreti ret hâlinde"), 076 ("tamamen hazır"), 078 ("oylamaya hazır"), 079 ("yurt dışında geçerli"); ana-yok-004–006 ("faizli olarak verildi"), ana-yok-013–015 (kalıp "Gösteri / Kazı / Yürüyüş izinli yapıldı"). Emre düzeltmeleri gözden geçirdi (2 Kasım): ana-olm-044 ("yarından itibaren") ve 079 ("hâlâ geçerli") eski hâline döndü; 045 "birazdan", 066 "Harç başvurusu reddedilirse ücret iade edilir"; "izinli / izinsiz yapıldı" da doğal bulunmadı, ana-yok-s05 şablonunun 3 çifti çıkarıldı. Toplam çıkarılan 19 çift, kalan 254. Eski ön izleme satırları `k3_onizleme.csv`'den silindi; k3_parti2 yeniden çalışınca eğitim + geliştirmedekiler tekrar ölçülür.
- 2. partinin 72 çifti için `veri/sablon_kontrol_parti2.xlsx` (Doğal mı + Anlam farklı mı) bekliyor.

**Düzeltmelerden sonra (commit 30534c1):** düzeltilen 8 eğitim + geliştirme çiftinin hepsi tam önbellekte doğru, ayrım 15,6–18,4. Eğitim + geliştirmede ayırt etme şartını geçen: hal -e/-den 57/72, -de/-den 5/15, -e/-de 3/10; olumsuzluk 69/69; -li/-siz 15/15. Kilit öncesi kalan: 2. parti doğallık + anlam kontrolü, **kök şablonları (H-A1/H-A2'nin kontrol grubu, henüz yok)**.

**2. parti gözden geçirmesi (Emre, `veri/sablon_kontrol_parti2.xlsx`):** 72 çiftten 12'si çıkarıldı (10 "doğal değil", 3 "anlam farkı yok"; "aktı" şablonunun üçü dahil). Toplam çıkarılan 31, kalan 308 çift (kök dahil).

**3. parti (2 Kasım, Emre'nin onayıyla):** testte -e/-den çifti 37'ye düşünce 6 şablon daha (18 çift, hepsi test): geçti, kaçtı, gitti, geri çağrıldı, yüzdü, sürüldü. Testte -e/-den 55 çift. Model ön izlemesi yok (test açılmaz); yalnız doğallık kontrolü (`veri/sablon_kontrol_parti3.xlsx`). "yurta" hatası (doğrusu "yurda") yakalandı, "pansiyon" ile değiştirildi; zeyrek bu yanlış biçimi kabul ediyordu.
3. parti gözden geçirmesi (Emre): 6 çift çıkarıldı ("geri çağrıldı" şablonunun üçü anlam farkı yok; hazineden geçti, iskeleden / tekneden yüzdü doğal değil). Testte -e/-den 49 çift.

**Kök ön izlemesi (commit ff9e9aa):** 33 eğitim + geliştirme kök çiftinin 32'si ayırt etme şartını geçiyor (isim 21/21, fiil 11/12; geçemeyen "ertelendi / iptal edildi", 1,4). Ayrım medyanı isim 17,7, fiil 18,4; iğnesiz 33/33 "yok". Dikkat: hal -e/-den tam önbellekte bile kökten belirgin şekilde daha az ayrılıyor (medyan ~9 / ~18). H-A1 göreli kayıp kullandığı için bu fark hesaba katılıyor, ama raporda ayrıca söylenmeli: model hal ekini sıkıştırmasız da zayıf okuyor.

**Olumsuzluk 3. parti:** testte olumsuzluk 18 çiftti (30 sınırının altında). 5 şablon (15 çift, hepsi test) eklendi: onaylandı, teslim edilmiş, uygulanacak, denetleniyor, kabul edilir. Testte olumsuzluk 33. Gözden geçirme: `veri/sablon_kontrol_olumsuzluk3.xlsx`.
Olumsuzluk 3. parti gözden geçirmesi (Emre): 15/15 E.

## 12. Kuru koşu: eğitim + geliştirme, ana deneyin tamamı (3 Kasım)

`analiz/kuru_kosu.ipynb`, `sonuclar/kuru_kosu.csv`, analiz `analiz/kuru_analiz.py`. 209 çift (Mert'in kök kontrolü henüz işlenmedi), 3 konum, SnapKV / ExpectedAttention / Knorm, StreamingLLM son konumda, 6 bütçe.

**Süre:** 155 dk, bağlam başına 7,2 sn, en yüksek GPU belleği 19,4 GB. Test bölümü (141 çift) aynı koşullarla ~1,7 saat. Soru-önce kontrolü ve serbest cevap ayrıca.

**K3:** tam önbellekte doğru olmayan bağlamlar ve ayrım < 4,4 olan çift-konumlar çıktı. En az bir konumda kalan çift: hal -e/-den 64/67, kök 33/33, olumsuzluk 67/67, -li/-siz 15/15, -de/-den ve -e/-de 10/25.

**Keşif sonuçları (test değil; çift başına konum ortalaması, üst bütçe 5120–7168):**

| | hal -e/-den | kök | olumsuzluk |
| --- | --- | --- | --- |
| Ayrım kaybı, SnapKV | 0,23 | 0,07 | 0,04 |
| Ayrım kaybı, ExpectedAttention | 0,25 | 0,03 | 0,04 |
| Eğilim kayması, SnapKV | +0,19 | 0,00 | −0,03 |
| Eğilim kayması, ExpectedAttention | +0,22 | 0,00 | −0,07 |

- H-A1 yönünde (hal > kök): iki yöntemde de p < 0,001. **Taban kontrolü:** yalnız tam önbellekte ayrımı ≥ 15 olan çiftlerde de sürüyor (SnapKV 0,25 / 0,08; Expected 0,17 / 0,03; p < 0,001). Yani "hal çiftleri zaten zayıftı" açıklaması yetmiyor.
- H-A2 yönünde değil: olumsuzluğun kaybı kökle aynı (p 0,65–0,76).
- H-A3 yönünde: olumsuzlukta eğilim olumsuza kayıyor, üst bütçede küçük (p < 0,01), alt bütçede büyük (−0,75 / −1,13).
- H-A4 yönünde: hal ekinde eğilim "-e"ye kayıyor (p ≤ 0,007). Soru sırası ve harf sırası dengeli, cümle biçimi; yani pilottaki -den → -e yönü bu tasarımda geri geldi. ExpectedAttention'da taban kontrolünde de sürüyor (+0,22); SnapKV'de ayrımı yüksek çiftlerde sıfıra yakın.
- Cevap türleri, üst bütçe SnapKV: "karşı" hal %2,2, olumsuzluk %1,5, kök %0,2. Karşı üreten benzersiz çift: hal 22 (18 şablon), olumsuzluk 21 (14), kök 2.
- Knorm: üst bütçede bile kayıp 0,5–0,8, kararsız %10,5; ayrı raporlanır (karar). StreamingLLM son konumda %98 doğru (iğne pencerede, beklenen).

## 13. Kuru koşu 2: soru önce ve serbest cevap (3 Kasım)

`analiz/kuru_kosu2.ipynb`, `sonuclar/kuru_soru_once.csv`, `sonuclar/kuru_serbest.csv`, analiz `analiz/kuru2_analiz.py`. Geliştirme bölümü (70 çift), orta konum. Karşılaştırma: kuru koşudaki aynı çift ve konumlar (soru sonra).

**Soru önce (soru metinle birlikte sıkıştırılıyor):** sıkıştırma neredeyse hiç kayıp vermiyor.

| | soru önce | soru sonra |
| --- | --- | --- |
| SnapKV 4096, ayrım kaybı (medyan) | 0,00 | 0,42 |
| SnapKV 2048 | 0,00 | 1,00 |
| ExpectedAttention 4096 | 0,00 | 0,54 |
| ExpectedAttention 2048 | 0,00 | 1,00 |
| Knorm 4096 | 0,13 | 0,89 |
| Doğru cevap, SnapKV / Expected 512 | %97 / %96 | (sonra koşulunda 512 yok) |

- Eşli Wilcoxon, her yöntem ve bütçede soru önce < soru sonra, p < 10⁻⁸. Soru önce kipinde hal ile kök arasında anlamlı fark yok (SnapKV 4096'da kayıplar 0,01 / 0,00).
- **Yorum:** sıkıştırıcı soruyu (iki aday cümleyi) görünce iğneyi tutuyor; 512 token'da bile. Kayıp, ve hal ekinin kökten fazla kaybı, **soruyu bilmeden sıkıştırma** durumuna özgü (önbelleğin sonraki sorular için saklandığı, gerçekçi çok-soru kullanımı). Ana koşulun "soru sonra" olması (D9) bu yüzden doğru; raporda bu kontrol, bulgunun sınırını çizen sonuç olarak verilir.
- Knorm soruyu kullanmayan bir yöntem olduğu hâlde soru önce kipinde daha iyi (4096'da 0,13). Muhtemel sebep: soru da önbellekte ve soru iki aday cümleyi içeriyor; sıkıştırma sonrası soru jetonlarının bir kısmı kalıyor. Betimsel not.

**Serbest cevap:** model harfli soruda tek bir harf üretiyor (A/B/C; 8 token hakkını kullanmıyor), yani gerçek bir "kendi cümlesiyle" cevap değil; ön kayıttaki "serbest cevap uyumu" bu olarak okunur. Açgözlü üretilen harf, ilk sıradaki en olası harfle 980/980 aynı: olasılık okumamız modelin gerçek çıktısını yansıtıyor. Tek sıranın cevabı ile 6 sıra ortalamasının cevabı %88 uyumlu; uyumsuzluğun çoğu (60 satır) tek sırada "doğru"nun "karşı"ya dönmesi, yani bilinen ilk seçenek eğilimi. 6 sıra ortalamasının gerekçesi.

**İngilizce çiftler (aynı gün):** çeviriler ve kontrolü Claude; Emre test bölümünden rastgele 20 satırı (tohum 2026) kontrol etti: 18 E, 2 H. "İlçe → district" doğru, değişmedi. "Ücretsiz → without a fee" az doğal ("free" daha yaygın) ama ek ↔ kelime eşlemesini korumak için bilerek bırakıldı; raporda not. Dosya `veri/ingilizce_rastgele20_kontrol.xlsx`.

## 14. Kilit öncesi denetim (3 Kasım)

Emre kilitten önce kapsamlı bir kontrol istedi. Analiz kodu: `analiz/test_analiz.py` (ön kayıtlı analiz; kuru koşuda denendi).

**Testte kalacak çift (tahmin, kuru koşu geçme oranlarıyla):** hal -e/-den 49 → ~45, olumsuzluk 33 → ~32, kök 36 → ~35. Üçü de 30 sınırının üstünde.

**Güç (test n'si; kuru koşu çiftlerinden şablon düzeyinde yeniden örnekleme, 2000 tekrar; en katı Holm eşiği 0,05/8 / düz 0,05):**

| | Üst bütçe SnapKV | Üst Expected | Alt bütçe SnapKV | Alt Expected |
| --- | --- | --- | --- | --- |
| H-A1 hal > kök | 0,98 / 1,00 | 1,00 / 1,00 | 0,88 / 0,98 | 0,92 / 0,98 |
| H-A2 olumsuzluk > kök | 0,00 / 0,03 | 0,01 / 0,04 | 0,00 / 0,02 | 0,06 / 0,19 |
| H-A3 olumsuzluk eğilim < 0 | 0,30 / 0,62 | 0,18 / 0,48 | 0,72 / 0,93 | 0,87 / 0,97 |
| H-A4 hal eğilim > 0 | 0,33 / 0,64 | 0,52 / 0,78 | 0,24 / 0,56 | 0,49 / 0,80 |

- H-A1 güçlü. H-A2 büyük olasılıkla sıfır çıkacak (kuru koşuda da öyleydi); yazıldığı gibi kalır.
- H-A3 üst bütçede zayıf, alt bütçede güçlü: olumsuz yöne kayma bütçe düştükçe büyüyor (üst −0,04 / −0,08; alt −0,75 / −1,12). Öneri: H-A3'ü alt bütçede (2048–4096) sınamak. Karar Emre'nin.
- H-A4 iki bütçe grubunda da orta güçte; SnapKV'de tam önbellekte ayrımı yüksek çiftlerde kayboluyor. Olduğu gibi kalır, sonuç dürüstçe raporlanır.

**Kod ↔ ön kayıt:** `ana.py` varsayılanları ön kayıtla aynı (bütçeler 7168–2048, SnapKV / Expected / Knorm / StreamingLLM yalnız son konum, 6 harf sırası, cümle biçimi, iğnesiz açık). Test belgeleri (48) keşif belgeleriyle kesişmiyor.

**Netleştirilen kurallar (ön kayıt metninde):** iğnesiz eleme simetrik ve çift düzeyinde (önceki metin "P(doğru) > 0,9 olan şablon" diyordu; iğnesiz satırda "doğru" yalnız v1'i gösterdiğinden olumsuz yöndeki önbilgiyi kaçırıyordu, örnek olm-019 p_karşı 0,9999); 30 sınırının nasıl sayıldığı; analiz kodu.

**Analiz kodu kuru koşu verisinde (keşif, yalnız deneme):** H-A1 iki yöntemde doğrulandı (p_holm < 10⁻⁴), H-A2 doğrulanmadı / zayıf, H-A3 ve H-A4 doğrulandı (n = 64–66 iken). Testte n daha küçük olacağı için H-A3 / H-A4 için yukarıdaki güç tablosu geçerli.

## 15. Test sonuçları: ön kayıtlı ana deney (3 Kasım)

`analiz/test_kosu.ipynb` (commit 46f1107 ile, kilitten sonra kod değişmedi), `sonuclar/test.csv`, `sonuclar/test_soru_once.csv`. Analiz kilitli koddan: `python analiz/test_analiz.py sonuclar/test.csv`, çıktı `sonuclar/test_analiz_cikti.txt`. 129 test çifti, 48 doğrulama belgesi.

**Eleme:** hal -e/-den 49 → 39 çift (K3), kök 36 → 36, olumsuzluk 33 → 31 (2'si iğnesiz kuralıyla). Hepsi ≥ 30, hipotezler geçerli.

**Hipotezler (Holm, 8 test):**

| | SnapKV | ExpectedAttention |
| --- | --- | --- |
| H-A1 hal > kök, ayrım kaybı (üst bütçe) | zayıf: fark 0,03 [−0,04, 0,11], p_holm 0,49 | **doğrulandı:** fark 0,12 [0,05, 0,19], p_holm 0,001 |
| H-A2 olumsuzluk > kök | doğrulanmadı (−0,01) | doğrulanmadı (−0,02) |
| H-A3 olumsuzluk eğilimi < 0 (alt bütçe) | **doğrulandı:** −1,17 [−1,66, −0,37], p_holm 0,0001 | **doğrulandı:** −1,27 [−1,97, −0,73], p_holm < 10⁻⁵ |
| H-A4 hal eğilimi > 0 (üst bütçe) | zayıf: +0,13 [0,01, 0,22], p_holm 0,09 | zayıf: +0,09, p_holm 0,88 |

Köşeli parantez: şablon düzeyinde küme bootstrap %95 GA.

- **Okuma:** olumsuzlukta olumlu cümle daha kırılgan: eğilim olumsuz tarafa kayıyor (iki yöntemde, güçlü). Ama bunun çoğu olumlu sürümün "metinde yok"a dönmesinden geliyor; olumsuz seçeneğin olasılığı artmıyor, yani model nadiren "olumsuz" diye okuyor (§25). Hal ekinin kökten fazla bozulması ExpectedAttention'da doğrulandı, SnapKV'de yön aynı ama anlamlı değil. Ayrım ölçüsü 18,4'te tavana dayandığı için (kök bağlamlarının %57'si tavanda, hal %7) etki büyüklüğü abartılı; tavansız ölçülerle Expected sonucu zayıflayarak duruyor (§25). Olumsuzluk ayrımı kökten fazla bozulmuyor (bilgi kaybı aynı, yönü farklı).
- **Duyarlılık (ayrım_tam ≥ 15):** test hal çiftlerinden yalnız 7'si bu eşiği geçiyor (tam önbellek ayrım medyanı hal 8,8, kök 18,2); hal hipotezleri için bilgi vermiyor. H-A3 bu alt kümede de sürüyor.
- **Soru önce kontrolü (test):** SnapKV / ExpectedAttention 512'de bile %97–99 doğru; tam önbellekle aynı. Kuru koşu 2 tekrarlandı.
- **Cevap türleri, üst bütçe:** "karşı" hal %1,6 / %1,1, olumsuzluk %0,4 / %0,2, kök 0. StreamingLLM son konumda %98 doğru, Knorm kararsız %10,6.

**Keşif (ön kayıtlı değil, `analiz/test_kesif.py`):** SnapKV'de hal kaybı kuru koşuda 0,23, testte 0,07; düşüş her partide var (parti 1: 0,12, parti 2: 0,08, parti 3: 0,06), yani yeni şablonlardan değil, büyük olasılıkla belge kümesinden (doğrulama belgeleri 27/5, 28/4) ya da keşifteki etkinin abartılı çıkmasından (kazananın laneti). ExpectedAttention'da düşüş daha az (0,25 → 0,17). Konum: iki kümede de kayıp baş ve ortada, son konumda yok.

**Sapma:** yok. Analiz kilitli kodla, yazıldığı gibi çalıştırıldı.

## 16. Veri madenciliği (H-3): ilk tam çalıştırma (3 Kasım)

`analiz/madencilik.ipynb` (Emre çalıştırdı, Korkut), tablolar `sonuclar/madencilik.xlsx`. Veri: kuru koşu + test, sıkıştırma satırları (SnapKV, ExpectedAttention, Knorm), K3 sonrası 35.928 satır, 338 çift, 122 şablon, 102 belge. Ders kontrol listesinin 16 adımı notebook'ta işaretli.

**Set karşılaştırması (PR-AUC, gruplu 5 kat × 3 tekrar, kazanç %95 GA):**

| Alt küme / hedef | Pozitif oranı | temel | + kategori | + ince | Kazanç (ince) |
| --- | --- | --- | --- | --- | --- |
| Hepsi / doğru değil | 0,287 | 0,70 | 0,70 | 0,72 | +0,013 / +0,015 |
| Hepsi / karşı | 0,090 | 0,30 / 0,31 | 0,31 | 0,38 / 0,39 | **+0,073 / +0,076** |
| Üst bütçe / doğru değil | 0,057 | 0,20 / 0,18 | 0,21 / 0,19 | 0,23 / 0,21 | +0,021 / +0,017 |
| Üst bütçe / karşı | 0,015 | 0,031 | 0,034 | 0,057 | **+0,024 / +0,022** |

(şablona / belgeye göre gruplama; bütün ince kazançların GA'sı sıfırın üstünde)

- **Yorum:** modelin yanlış cevap verip vermediğini neredeyse tamamen bütçe ve iğnenin konumu belirliyor (SHAP: bütçe oranı 1,40, konum 0,37, sonra yöntem). Biçimbilim buna az şey katıyor. Ama cevabın **öbür sürüme dönüp dönmediğini** (karşı) ek türü, ses ve sürüm belirgin biçimde daha iyi tahmin ediyor: PR-AUC 0,30'dan 0,38'e; üst bütçede 0,031'den 0,057'ye (neredeyse iki kat). Kısaca: bütçe bilginin gidip gitmediğini, ek ise **hangi yöne** yanlış okunacağını belirliyor.
- **Düzeltme (5 Kasım):** bu "karşı" kazancının çoğu Knorm satırlarından (karşı satırlarının %83'ü) ve sürümü ele veren `ses` sütunundan geliyor; ayrıca K3'ün ayrım şartı uygulanmamıştı. Tam K3, Knorm hariç, `ses`/`surum` olmadan karşı PR-AUC 0,023 → 0,035 (taban %1,6), yani katkı küçük. Bu bölümün yerine geçen madencilik `analiz/madencilik.ipynb` (§25); bu ilk deneme `analiz/arsiv/madencilik_ilk.ipynb`, tablosu `sonuclar/arsiv/madencilik_ilk.xlsx`.
- **Apriori (SnapKV + Expected, taban karşı oranı %2,3):** en güçlü kurallar olumlu sürümün olumsuz okunması: "alt bütçe & -di/-medi & olumlu sürüm" → karşı, güven %13,7, lift 6,0; "alt bütçe & değil & olumlu sürüm" → lift 5,9. H-A3 bulgusunun kural madenciliğindeki karşılığı.
- **Çift düzeyi regresyon:** göreli ayrım kaybı çift özellikleriyle tahmin edilemiyor (R² 0,02–0,08). Kayıp çift içinde bağlama ve konuma bağlı; çiftin kendisi belirleyici değil.
- Keşif niteliğinde (test verisi H-1 için ön kayıtlı analizde kullanıldıktan sonra); hiperparametre seçimi bütün veride, setler aynı ayarla yarışıyor.

## 17. Keşif: ek ayrı token olunca (morfem / minimal bölme, test çiftleri, 4 Kasım)

**Ön kayıtlı değil.** `analiz/bolme_test.ipynb` (commit 7c9b990), `sonuclar/test_bolme.csv`; analiz `analiz/bolme_analiz.py`, çıktı `sonuclar/bolme_analiz_cikti.txt`. Test bölümü, hal eki 54 + olumsuzluk 30 çift ("değil" hariç), SnapKV ve ExpectedAttention, 6 bütçe, 3 konum. Normal bölme `sonuclar/test.csv`'den. K3 her bölmede kendi tam önbelleğine göre.

**Tam önbellek (sıkıştırma yok):** eki zorla ayrı token yapmak okumayı bozuyor.

| | normal | morfem | minimal |
| --- | --- | --- | --- |
| hal -e/-den doğru oranı | 0,99 | 0,93 | 0,93 |
| hal -e/-den ayrım medyanı | 6,3 | 3,7 | 3,8 |
| olumsuzluk doğru oranı | 0,98 | 0,92 | 0,92 |

**Sıkıştırma altında (üst bütçe, K3 sonrası):** ayrı token eki korumuyor. ExpectedAttention'da hal kaybı artıyor (normal 0,17 → morfem 0,23, minimal 0,24; eşli Wilcoxon p 0,01 / 0,003), SnapKV'de değişmiyor (0,07). "Karşı" cevap hal -e/-den'de iki katı (Expected %1,6 → %3,8–3,9; SnapKV %1,7 → %2,8–3,0). Olumsuzlukta fark yok (morfem ve minimal olumsuzlukta aynı bölmeyi veriyor).

**Tutulma:** ayrı ek token'ı daha çok tutulmuyor; ExpectedAttention'da ek token'ının tutulma oranı biraz düşüyor (0,815 → 0,79).

**Yorum:** bulgu Qwen'in eki kökle birleştirmesinin bir yan ürünü değil; ek ayrı token olunca durum düzelmiyor, biraz kötüleşiyor. Tokenlaşmayı değiştirmek bir çözüm değil (model alışmadığı bölmede eki zaten daha zayıf okuyor, "Broken Tokens" ile uyumlu). Çözüm sıkıştırma tarafında aranmalı: ayırt edici token'ları koruyan ya da geri koyan bir kural (H5 geri yükleme deneyi, TÜBİTAK önerisindeki "eki koruyan sıkıştırma").

**Kaynakla destek (5 Kasım):** Toraman, Yilmaz, Şahinuç ve Ozcelik (2023), *Impact of Tokenization on Language Models: An Analysis for Turkish*, ACM TALLIP 22(4), doi:10.1145/3578707. Zemberek ek ayrımına dayalı biçimbilimsel tokenizer'la **sıfırdan eğitilen** Türkçe RoBERTa, BPE/WordPiece'a yakın sonuç veriyor (çoğu görevde biraz geride). Bizdeki bozulma bölmenin kendisinden değil, modelin bu bölmeyle eğitilmemiş olmasından: Qwen BPE ile eğitildi, biz sonradan zorla böldük. Konumlama: onlar biçimbilimsel bilgiyi tokenizer'a koyuyor (yeniden eğitim gerekir); biz aynı bilgiyi (zeyrek) sıkıştırma kuralına koyuyoruz (`deney/koruma.py`, "ekli" kuralı), hazır modelde, eğitimsiz.

## 18. Llama-3.1-8B-Instruct ile test tekrarı (ek ön kayıt, 4 Kasım)

Ek ön kayıt `notlar/ana_deney_kayit_llama.md` (Sapma 3: yalnız resmi `meta-llama/Llama-3.1-8B-Instruct`). Koşu commit 05412d4, `sonuclar/llama_test.csv` (16 383 satır, Qwen testiyle aynı ızgara, eksiksiz). Ön kontrol geçti: 20/20 doğru, kütle 0,9995. Analiz `analiz/llama_analiz_atla.py` (test_analiz.py ile aynı, yalnız boş kalan duyarlılık bölümü atlanır, Sapma 4), çıktı `sonuclar/llama_analiz_cikti.txt`.

**Tam önbellek:** Llama çoğu soruyu doğru cevaplıyor (hal %97, kök %94, olumsuzluk %97) ama çok daha az emin. Ayrım medyanı hal 2,3 (Qwen 6,0), kök 4,3 (Qwen 18,4), olumsuzluk 5,5 (Qwen 18,4); p_yok ortalaması 0,10–0,16 (Qwen 0,01–0,02).

**Ön kayıtlı sonuç:** K3'ün ayrım eşiği (4,4) çoğu çifti eliyor: hal 49 → 4, kök 36 → 22, olumsuzluk 33 → 29. Üç grup da 30'un altında, bu yüzden **kurala göre bütün hipotezler yalnız betimsel**. Yön yine de Qwen'le aynı: H-A1 etki SnapKV 0,09, Expected 0,14 (hal > kök); H-A3 SnapKV −0,31 (p_holm 0,014), Expected −0,49 (p_holm 5,5e-05), yani düşük bütçede olumsuzluk "olumsuz"a kayıyor. H-A2 yine yok.

**Keşif (ön kayıtlı değil, `analiz/llama_kesif_esiksiz.py`):** eşik Qwen'e göre seçilmişti; eşik 0 alınınca (yalnız tam önbellekte doğru şartı) hal 49, kök 35, olumsuzluk 32 çift kalıyor. H-A1 Expected 0,09 (p_holm 0,02), SnapKV 0,09 (p_holm 0,075); H-A3 iki yöntemde de güçlü (−0,21 / −0,45); H-A2 ve H-A4 yok. Qwen'deki tablo (Expected'de hal > kök doğrulandı, SnapKV zayıf; H-A3 güçlü) Llama'da aynı yönde görünüyor; ama bu keşif sonucu (eşik sonradan kaldırıldı), ön kayıtlı Llama sonucu betimsel.

**Yorum:** iki bulgu (hal ekinin kökten fazla kaybolması, olumsuzlukta olumlu cümlenin daha kırılgan olması) iki farklı modelde aynı yönde. Llama Türkçe eki tam önbellekte bile zayıf ayırıyor, bu yüzden ön kayıtlı kural Llama sonucunu "betimsel" sayıyor; raporda böyle yazılmalı, eşiksiz keşif ayrıca verilir. StreamingLLM son konum doğru 0,88; Knorm kararsız oranı 0,17.

## 19. İngilizce set: Qwen3-8B ile test (ek ön kayıt, 4 Kasım)

Ek ön kayıt `notlar/ana_deney_kayit_ingilizce.md` (kilit 14ad108). Koşu `sonuclar/ingilizce_test.csv` (16 383 satır, Türkçe testle aynı ızgara, eksiksiz), samanlık 48 Vikipedi makalesi (`veri/en_belgeler.csv`). Ön kontrol geçti: 17/20 doğru, kütle 1,00. Analiz `analiz/ingilizce_analiz.py`, çıktı `sonuclar/ingilizce_analiz_cikti.txt`. Duyarlılık bölümü bu sefer çökmedi.

**Eleme:** hal 49 → 42, kök 36 → 34, olumsuzluk 33 → 31 (hepsi ≥ 30, hipotezler sınanabilir).

**İngilizcede H-A1–H-A4 (Holm 8):**

| | SnapKV | ExpectedAttention |
| --- | --- | --- |
| H-A1 hal (to/from) > kök | 0,084, p_holm 0,012, **doğrulandı** | 0,075, p_holm 0,021, **doğrulandı** |
| H-A2 olumsuzluk > kök | zayıf | zayıf |
| H-A3 olumsuzluk "olumsuz"a kayar (alt bütçe) | −0,43, p_holm 0,035, **doğrulandı** | −1,21, p_holm 1,2e-07, **doğrulandı** |
| H-A4 hal yönlü kayma | zayıf | zayıf |

**H-E1 (kayıp TR − EN, hal ile kök, Holm 2):** fark yok. SnapKV −0,03 (GA −0,13 / 0,06), Expected +0,03 (GA −0,10 / 0,15), p_holm 0,92. Üst bütçede hal kaybı medyanı TR 0,08 / 0,16, EN 0,09 / 0,12; kök TR 0,05 / 0,06, EN 0,01 / 0,05.

**Yorum:** Türkçedeki bulgu İngilizcede de var. to / from gibi küçük dil bilgisi kelimeleri, içerik kelimelerinden (kök) daha çok ayırt edilemez hâle geliyor; Türkçedeki hal ekinden farklı olduğuna dair kanıt yok (H-E1 GA'ları etkinin kendisinden geniş, eşdeğerlik sınanmadı). Yani mesele "Türkçede ek kelimenin içinde" olması değil; seçenekleri ayıran parçanın küçük bir dil bilgisi işaretçisi (ek ya da edat) olması. Olumsuzlukta eğilimin düşük bütçede olumsuz tarafa kayması (olumlu cümlenin daha kırılgan olması) da iki dilde ve iki modelde (Qwen, Llama) aynı yönde; en tutarlı bulgu bu. İngilizce set Türkçenin eşdeğeri değil: İngilizce samanlıkta seçenek kelimeleri geçebiliyor (to/from %96–100), Türkçede bu dışlanmıştı. Sınırlılık: samanlık türü farklı (TBMM / Vikipedi); H-E1 kökle düzeltilmiş olsa da "dil farkı yok" yerine "bu iki set arasında fark bulunmadı" diye yazılmalı. İngilizcede sıkıştırma altında yanlış yerine daha çok "metinde yok" deniyor (Expected üst bütçe hal %14).

## 20. H5 geri yükleme: ayırt edici token'ları geri koymak (ek ön kayıt, 5 Kasım)

Ek ön kayıt `notlar/ana_deney_kayit_geri.md` (kilit 7f19696). Koşu `sonuclar/geri.csv` (36 285 satır, 123 çift: hal, kök, olumsuzluk; SnapKV ve ExpectedAttention, 6 bütçe, 3 konum). Kontrol koşusu geçti (geri konan token'lar tutuluyor, bütçe aynı, taban ana testle aynı). Analiz `analiz/geri_analiz.py`, çıktı `sonuclar/geri_analiz_cikti.txt`. Tutulma kontrolü: +fark'ta fark_tutulan 1,00, +iğne'de iğne_tutulan 1,00, +rastgele'de tabanla aynı.

**Hipotezler (Holm 6):**

| | SnapKV | ExpectedAttention |
| --- | --- | --- |
| H5-1 fark geri konunca hal kaybı azalır | 0,23 [0,15; 0,28], **doğrulandı** | 0,17 [0,13; 0,23], **doğrulandı** |
| H5-2 rastgele koymaktan daha çok | 0,22 [0,15; 0,27], **doğrulandı** | 0,17 [0,13; 0,24], **doğrulandı** |
| H5-3 olumsuzlukta "olumsuz"a kayma azalır (alt bütçe) | 0,29 [−0,08; 0,65], p_holm 0,051, zayıf | 0,85 [0,28; 1,13], **doğrulandı** |

**Betimsel (hal, çift başına medyan kayıp, bütün bütçeler):** SnapKV taban 0,35 → +fark 0,16 → +iğne 0,03; rastgele 0,35 (etkisiz). ExpectedAttention 0,41 → 0,26 → 0,03; rastgele 0,42. Kökte de fark geri konunca kayıp düşüyor (SnapKV 0,24 → 0,06). Olumsuzlukta eğilim kayması Expected −0,65 → −0,20, iğne geri konunca ~0.

**Yorum:** kayıp gerçekten iğnenin önbellekten atılmasından geliyor: iğne cümlesinin tamamı geri konunca kayıp neredeyse sıfırlanıyor, aynı sayıda rastgele token koymak hiçbir şey değiştirmiyor. Yalnız ayırt edici token'ları (ek, "değil") korumak hal kaybının yaklaşık yarısını geri getiriyor; geri kalanı aynı cümledeki komşu token'larda. Yani "eki koruyan sıkıştırma" işe yarar ama tek başına yetmez; ekin bulunduğu kelimeyi ya da cümleyi birlikte korumak gerekir. Bu deneyde hangi token'ın ayırt edici olduğunu biz biliyoruz; gerçek bir yöntem bunu soruyu görmeden tahmin etmek zorunda (sonraki adım: biçimbilimsel işaretlere dayalı bir koruma kuralı).

## 21. Keşif: soruyu görmeden koruma kuralları (5 Kasım)

**Ön kayıtlı değil.** `analiz/koruma_kesif.ipynb`, `deney/koruma.py`, `sonuclar/koruma_kesif.csv` (7410 satır, 190 çift; eğitim + geliştirme, test verisine dokunulmadı). Qwen3-8B, SnapKV ve ExpectedAttention, bütçe 6144 / 4096 / 2048, orta konum. Analiz `analiz/koruma_analiz.py`, çıktı `sonuclar/koruma_analiz_cikti.txt`. Kontrol geçti (bütçe aynı, taban kuru koşuyla aynı, iğnedeki hal ekli kelime işaretlendi).

Kurallar (bütçe eşit, puan kelime düzeyine çıkarılır): **kelime** = her kelime bütün tutulur ya da atılır; **ekli** = yalnız hal eki (-e, -den, -de) ya da olumsuzluk taşıyan kelimelerde (zeyrek).

**Sonuç (çift başına kayıp azalması, bütün bütçeler, düzeltmesiz):**

| | SnapKV hal | SnapKV olumsuzluk | Expected hal | Expected olumsuzluk | kök (ikisi) |
| --- | --- | --- | --- | --- | --- |
| kelime | +0,02 (p 0,49) | −0,02 | −0,06 | −0,14 | kötüleşiyor |
| **ekli** | **+0,02 (p 0,003)** | 0,00 | **+0,05 (p < 0,001)** | −0,03, olumsuza kayma artıyor (−0,16) | değişmiyor |

- Bütçe 6144'te ekli kuralıyla hal kaybı SnapKV 0,25 → 0,16, Expected 0,37 → 0,27; anlamca yakın hal çiftlerinde Expected 0,52 → 0,19. Bütçe 2048'de her şey kayıp (kayıp ~1), kural kurtarmıyor.
- **kelime** kuralı (her kelimeyi bütün tutmak) işe yaramıyor, Expected'de zarar veriyor: bütçe kelimelere yayılınca önemli token'lar çıkıyor.
- **ekli** kuralı hal ekinde küçük ama tutarlı bir kazanç veriyor, kök çiftlerine zarar vermiyor. H5'teki üst sınırın (fark geri konunca hal kaybı ~0,2 azalıyordu) ancak küçük bir kısmı: soruyu görmeden hangi ekin önemli olduğunu bilmek zor.
- Olumsuzlukta ekli kuralı yardım etmiyor, Expected'de "olumsuz"a kaymayı artırıyor. Olası neden: kural yalnız olumsuz sürümdeki fiili ("edilmedi") korur, olumlu sürümdeki ("edildi") işaretsiz kalır; korunan bilgi tek yönlü.
- Sonraki deneme (keşif): olumsuzlukta fiillerin hepsini (olumlu ve olumsuz) işaretlemek; hal ekinde yalnız iğne benzeri kısa cümleler değil, metindeki bütün ekli kelimeler korunduğu için bütçe yayılıyor, kelime başına koruma yerine ek token'ının kendisini (ve bir komşusunu) korumak.

## 22. Keşif: koruma kuralları, 2. deneme (5 Kasım)

**Ön kayıtlı değil.** `analiz/koruma_kesif2.ipynb`, `sonuclar/koruma_kesif2.csv` (9690 satır; §21 ile aynı çiftler, bütçeler, konum). Çıktı `sonuclar/koruma_analiz2_cikti.txt`. Kontrol geçti: §21 ile ortak 5130 satırda (taban, ~ekli, tam, iğnesiz) p_dogru farkı 0.

Yeni kurallar: **ekli_fiil** = ekli + zaman eki taşıyan bütün fiiller (olumlu "edildi" de korunur); **ek_token** = ekli kelimelerde yalnız ekin başladığı token ve sonrası.

**Sonuç (çift başına kayıp azalması, bütün bütçeler, düzeltmesiz):**

| | SnapKV hal | SnapKV olumsuzluk | Expected hal | Expected olumsuzluk | kök SnapKV / Expected |
| --- | --- | --- | --- | --- | --- |
| ek_token | +0,015 (p 0,001) | 0,00 | +0,03 (p < 0,001) | 0,00 | 0,00 / 0,00 |
| ekli (§21) | +0,02 (p 0,003) | 0,00 | +0,05 (p < 0,001) | −0,03 | 0,00 / +0,01 |
| ekli_fiil | **+0,04 (p 0,001)** | 0,00 | **+0,05 (p < 0,001)** | **−0,045**, olumsuza kayma artıyor (−0,21) | +0,01 / +0,02 |

- **ek_token, ekli'den zayıf.** Yalnız ek token'ını korumak kelimenin tamamını korumaktan az kazandırıyor. H5 ile aynı yönde: bilgi yalnız ek token'ında değil, kelimenin geri kalanında (ve cümlede).
- **ekli_fiil hal ekinde en iyisi** (SnapKV'de ekli'nin iki katı), kökte de küçük kazanç veriyor. Muhtemel neden: iğne cümlesinin fiili de korunuyor, yani etki ekten çok "iğne cümlesinin daha çok parçası kalıyor".
- **Olumsuzlukta tahmin tutmadı.** Olumlu fiilleri de korumak kaymayı azaltmadı, Expected'de olumsuza kaymayı daha da artırdı. **Düzeltme (5 Kasım):** bu, §21'deki "tek yönlü işaret" açıklamasını çürütmüyor: zeyrek olumlu cevapların yalnız 18/33'ünde fiili işaretleyebildi (sıfat-fiilleri ve "hazır" gibi kelimeleri sıfat okuyor), yani olumlu fiiller tam korunmadı. Açıklama ne doğrulandı ne çürütüldü. Olumsuzluk kaybı yalnız bütçe 4096'da var (6144'te 0, 2048'de hepsi kayıp).
- Bütün kurallar H5 üst sınırının (fark geri konunca hal kaybı ~0,2 azalıyor) küçük bir kısmı. Soruyu görmeden çalışan basit kurallarla kayıp ancak 0,02–0,05 azalıyor.
- Raporda: "soruyu görmeden ek koruma kuralı küçük ama tutarlı kazanç verir (hal eki), olumsuzlukta vermez; ekin kendisi değil kelime / cümle bağlamı önemli." Keşif sonucu; test verisinde doğrulanmadı.

## 23. H6: koruma kuralı test verisinde (ek ön kayıt, 5 Kasım)

Ek ön kayıt `notlar/ana_deney_kayit_koruma.md` (kilit d09b5b2). Koşu `sonuclar/koruma_test.csv` (test çiftleri, hal / kök / olumsuzluk, SnapKV ve ExpectedAttention, 6 bütçe, 3 konum). Kontrol koşusu geçti (bütçe aynı, taban ana testle aynı). Analiz `analiz/koruma_test_analiz.py`, çıktı `sonuclar/koruma_test_analiz_cikti.txt`.

**H6 (Holm 2): ekli_fiil kuralı hal eki kaybını azaltır, bütün bütçeler**

| | etki (medyan) | %95 GA | karar |
| --- | --- | --- | --- |
| SnapKV | 0,045 | [0,032; 0,063] | **doğrulandı** |
| ExpectedAttention | 0,136 | [0,081; 0,207] | **doğrulandı** |

- **Betimsel (hal, çift başına medyan kayıp):** SnapKV 0,35 → 0,30; ExpectedAttention 0,41 → 0,28. Karşılaştırma için H5'te ayırt edici token'lar (soruyu bilerek) geri konunca 0,16 / 0,26 idi. Yani ExpectedAttention'da soruyu görmeyen kural bu üst sınıra yaklaşıyor (0,28'e karşı 0,26); SnapKV'de kazancın küçük bir kısmı.
- Keşifteki etki (§22: 0,04 / 0,05) testte tekrarlandı, Expected'de daha büyük çıktı.
- **Kök:** küçük kazanç (0,01–0,015), zarar yok.
- **Olumsuzluk:** kural yardım etmiyor (kayıp değişmiyor). Keşifteki gibi ~ekli kuralı alt bütçede "olumsuz"a kaymayı artırıyor (SnapKV −0,16, Expected −0,18, p < 0,01). ekli_fiil'de bu artış yok (−0,05 / 0,00, anlamsız).
- **Rapor / TÜBİTAK için:** "Soruyu görmeden, yalnız biçimbilim işaretlerine bakan basit bir koruma kuralı (hal ekli ve çekimli kelimeleri bütün tutmak) hal eki kaybını ön kayıtlı testte azalttı (iki yöntemde de); olumsuzlukta etkisiz." Tek model (Qwen3-8B), tek dil.

## 24. H5 İngilizcede (ek ön kayıt, 5 Kasım)

Ek ön kayıt `notlar/ana_deney_kayit_geri_ingilizce.md`. Koşu `sonuclar/ingilizce_geri.csv`, analiz `analiz/geri_analiz.py`, çıktı `sonuclar/ingilizce_geri_analiz_cikti.txt`. Tutulma kontrolü geçti (+fark'ta fark 1,00, +iğne'de iğne 1,00, +rastgele tabanla aynı).

**Hipotezler (Holm 6): altısı da doğrulandı.**

| | SnapKV | ExpectedAttention |
| --- | --- | --- |
| H5-1 fark geri konunca hal (to/from) kaybı azalır | 0,16 [0,12; 0,21] | 0,15 [0,11; 0,18] |
| H5-2 rastgele koymaktan daha çok | 0,16 [0,13; 0,21] | 0,15 [0,11; 0,18] |
| H5-3 olumsuzlukta "olumsuz"a kayma azalır (alt bütçe) | 0,28 [0,05; 0,73] | 0,87 [0,41; 1,05] |

- **Betimsel (hal, medyan kayıp):** SnapKV 0,31 → +fark 0,12 → +iğne ~0; rastgele 0,31. Expected 0,43 → 0,24 → ~0; rastgele 0,42.
- Türkçe H5 (§20) ile aynı tablo: kayıp iğne token'larının atılmasından geliyor, ayırt edici kelimeyi geri koymak kaybın yarısından fazlasını kurtarıyor, rastgele token hiçbir şey yapmıyor. Türkçede SnapKV'de H5-3 zayıftı (p_holm 0,051), İngilizcede doğrulandı.
- Yorum: iki dilde aynı mekanizma görülüyor. Türkçede ayırt edici bilgi ekte, İngilizcede ayrı kelimede (to/from, not); ikisinde de atılan o küçük parça.

## 25. Duyarlılık: ayrım tavanı, şablon düzeyi, token sayısı; ifade düzeltmeleri (5 Kasım)

**Ön kayıtlı değil.** Bağımsız incelemenin (`/mnt/project-files/inceleme/bagimsiz_inceleme.md`) bulduğu ölçüm sorunları. Analiz `analiz/duyarlilik_tavan.py`, çıktı `sonuclar/duyarlilik_tavan.txt`. Eleme ön kayıtla aynı (iğnesiz + K3), çift kümesi aynı. Ön kayıtlı sonuçlar (§15) değişmedi; bu bölüm onların ne kadar sağlam olduğunu gösteriyor.

**Tavan.** `ayrim` en çok 18,42 olabiliyor (olasılıklar 4 basamağa yuvarlanıyor, E = 1e-4). Tam önbellekte tavandaki çift-konum oranı: kök %57, olumsuzluk %61, hal %7. Kökün kaybı tavanda görünmüyor, H-A1 hal lehine kayıyor.

| H-A1 hal > kök, üst bütçe | SnapKV fark (p çift / p şablon) | Expected fark (p çift / p şablon) |
| --- | --- | --- |
| Ön kayıtlı ölçü (ayrım kaybı) | 0,034 (0,12 / 0,046) | 0,116 (< 0,001 / 0,003) |
| Tavandaki bağlamlar dışarıda | 0,019 (0,18 / 0,072) | 0,097 (0,019 / 0,028) |
| Tavansız ölçü: p_doğru düşüşü | 0,006 (0,46 / 0,61) | 0,015 (0,044 / 0,049) |

- **Okuma:** Expected'de hal > kök üç ölçüde de aynı yönde ve sınırda anlamlı; büyüklüğü ön kayıtlı ölçünün gösterdiğinden küçük. SnapKV'de tavansız ölçüyle fark yok.
- H-A2 (olumsuzluk > kök) hiçbir ölçüde yok.
- **Şablon düzeyi** (her şablonun ortalaması, Mann–Whitney): ön kayıtlı sonuçlar duruyor (H-A1 Expected p 0,003), ama çift düzeyi p'ler (10⁻⁵ gibi) gerçeği yansıtmıyor; raporda şablon düzeyi p verilmeli.

**H-A3 olasılıkla (alt bütçe, olumsuzluk).** Olumsuz seçeneğin olasılığı **artmıyor, azalıyor** (medyan SnapKV −0,19, Expected −0,15). Doğru cevabın olasılığı olumlu sürümde daha çok düşüyor (SnapKV 0,55 / 0,44, Expected 0,54 / 0,39). Yani log oranlı eğilim olumsuz tarafa kayıyor çünkü olumlu cümle daha çok kayboluyor ("metinde yok"a dönüyor), model olumsuz diye okumuyor. Doğru ifade: **"olumlu cümle daha kırılgan"**.

**Token sayısı.** Ayırt edici token sayısı (`fark_tok`) kökte ortalama 2,85 (1,5–4,5), halde 1,41 (1–2,5). Hal ve kök çiftlerinde, şablona göre kümelenmiş standart hatalı regresyon:

| Hal katsayısı | SnapKV | Expected |
| --- | --- | --- |
| ayrım kaybı ~ hal | +0,058 (p 0,054) | +0,150 (p < 0,001) |
| ayrım kaybı ~ hal + fark_tok | +0,072 (p 0,018) | +0,136 (p 0,024) |
| p_doğru düşüşü ~ hal | +0,003 (p 0,85) | +0,026 (p 0,13) |
| p_doğru düşüşü ~ hal + fark_tok | +0,034 (p 0,16) | +0,027 (p 0,23) |

- fark_tok'un kendi etkisi her modelde sıfıra yakın; hal etkisi onu sabitleyince küçülmüyor. Ama iki grubun ortak bölgesi dar (fark_tok 1,5–2,5'te 23 hal, 17 kök çift), regresyon bu bölgenin dışına taşıyor. Bu veriyle "ek mi, kısa parça mı" ayrılamıyor; token sayısı eşit yeni kök çiftleri gerekir.

**İfade düzeltmeleri (bu bölümle birlikte, aynı commit):** §15 olumsuzluk okuması ("olumsuz cevaba itiyor" → "olumlu cümle daha kırılgan") ve tavan notu; §16 madencilik kazancının Knorm ve `ses` kaynaklı olduğu; §18 "aynen tekrar ediyor" → "aynı yönde, keşif"; §19 "hal ekiyle aynı ölçüde" → "farklı olduğuna dair kanıt yok" ve İngilizce setin eşdeğer olmadığı; §22 "tek yönlü açıklama yeterli değil" yanlıştı (olumlu fiiller zeyrek ile yalnız 18/33 işaretlendi); §24 "dilden bağımsız" → "iki dilde aynı mekanizma".

**Madencilik bölümü (yeniden kuruldu):** `analiz/madencilik.ipynb` + `analiz/madencilik.py`, tablolar `sonuclar/madencilik/`. Token kaydı ana veri (keşif 54 belge / 432 000 token, doğrulama 48 belge / 384 000 token), model keşifte ayarlanıp doğrulamada bir kez ölçülüyor. Atılmayı çoğunlukla konum belirliyor (AUC 0,85); biçimbilim katkısı küçük ama yeni belgelerde de var (SnapKV +0,002, Expected +0,013, GA sıfırı içermiyor). Apriori kuralları doğrulama belgelerinde tekrar ediyor; -den eki token'ı -e'ninkinden sık atılıyor (SnapKV %60 / %54, Expected %68 / %51). Kümeleme: test çiftlerinin bozulma profili dilbilgisi grubunu izlemiyor (ARI 0,02); hal çiftleri tam önbellekte bile karşı seçeneğe %17 olasılık veriyor (kök %1), yani baştan sınıra yakın; tavan sorunuyla aynı yöne işaret ediyor.

**Hâlâ açık (GPU ya da yeni veri gerekir):** olasılıkları yuvarlamadan kaydedip yeniden koşmak; token sayısı eşit kök çiftleri; koruma kuralı için rastgele kelime kontrolü; İngilizce samanlıkta seçenek kelimesi dışlama; yeni, dokunulmamış test seti.

## 26. Qwen3-4B ile tekrar ve H6 kuralı (ek ön kayıt, 6 Kasım)

Ek ön kayıt `notlar/ana_deney_kayit_qwen4b.md` (kilit 366f835; Sapma 1–2 yalnız süre ölçümü hücresi). Koşu `sonuclar/qwen4b_test.csv` (34 959 satır, ızgara eksiksiz, 129 çift). Ön kontrol geçti, sınırda: 20 satırda doğru 0,65 (eşik 0,60), kütle 1,00. Çıktılar `sonuclar/qwen4b_analiz_cikti.txt`, `sonuclar/qwen4b_koruma_cikti.txt`; tavan duyarlılığı (`analiz/duyarlilik_tavan.py`, keşif) `sonuclar/qwen4b_duyarlilik.txt`.

**Eleme:** hal 49 → 28 (15 şablon), kök 36 → 35, olumsuzluk 33 → 32. Hal 30'un altında: **kurala göre hal içeren hipotezler (H-A1, H-A4, H6) betimsel.**

| | SnapKV | ExpectedAttention |
| --- | --- | --- |
| H-A1 hal > kök (ayrım kaybı, üst bütçe) | 0,107 [0,04; 0,24], p_holm 0,16, betimsel | 0,146 [0,06; 0,34], p_holm 0,004, betimsel |
| H-A2 olumsuzluk > kök | doğrulanmadı | zayıf |
| H-A3 olumsuzluk eğilimi < 0 (alt bütçe) | −1,33, p_holm 0,003, **doğrulandı** | −0,96, p_holm 0,003, **doğrulandı** |
| H-A4 hal eğilimi > 0 | +0,45, p_holm 0,002, betimsel | +0,54, p_holm 0,003, betimsel |
| H6 ekli_fiil hal kaybını azaltır | 0,027 [0,002; 0,11], betimsel | 0,131 [0,10; 0,21], betimsel |

- **8B ile aynı yön**, ön kayıttaki okumaya göre "boyuttan bağımsız (4B–8B)", ama hal tarafı betimsel. H6 Expected etkisi 8B ile neredeyse aynı (0,13 / 0,14).
- **Tavan 4B'de yok** (tam önbellekte tavanda: kök %8, hal %0, olumsuzluk %28). Buna rağmen ayrım kaybında hal > kök duruyor (Expected şablon düzeyi p 0,006, SnapKV 0,064). Yani 8B'deki H-A1 farkı yalnız tavandan gelmiyor. Ama tavansız ölçüde (p_doğru düşüşü) fark yine küçük ve anlamsız (0,008 / 0,012): hal çiftlerinde kaybolan, iki seçeneği ayırma gücü; doğru cevabın olasılığı kökle aynı ölçüde düşüyor.
- **H-A4 4B'de güçlü:** hal ekinde eğilim "-e" tarafına kayıyor (8B'de zayıftı).
- **H6 özgüllüğü:** ekli_fiil kuralı kök çiftlerinde de kaybı azaltıyor (SnapKV 0,031, Expected 0,031). Kazancın bir kısmı ekten değil iğne cümlesinin fiilinin korunmasından; rastgele kelime kontrolü eksikliği (§25) burada da geçerli.
- **H-A3 olasılıkla (keşif):** 8B ile aynı. Olumsuz seçeneğin olasılığı azalıyor (−0,11 / −0,10); olumlu sürüm daha çok kaybediyor (0,48 / 0,40, 0,43 / 0,33). "Olumlu cümle daha kırılgan".
- Knorm kararsız oranı 0,32 (8B 0,11); StreamingLLM son konum doğru 0,91.
- **Süre (T5, betimsel, Qwen3-8B, 10 test bağlamı, ~8000 token / ~2800 kelime, `sonuclar/kural_sure.csv`):** kural işaretleme (zeyrek, CPU) soğuk önbellekle medyan 1,92 sn, ön doldurma (GPU) 1,65 sn. Aynı kelimeler önbellekteyken işaretleme 0,015 sn. Yani ilk kez görülen metinde kural ön doldurmadan biraz uzun sürüyor; kelime önbelleği dolunca maliyet ihmal edilebilir. İşaretleme yalnız metne bakıyor, ön doldurmayla paralel çalıştırılabilir (denenmedi).

## 27. Tavan incelemesi: yuvarlamadan yeniden koşu (keşif, 24–25 Kasım)

**Ön kayıtlı değil.** §25'te "hâlâ açık" kalan ilk madde. `deney/ana.py` artık her satıra yuvarlanmamış log olasılık da yazıyor (`lp_dogru`, `lp_karsi`, `lp_yok`; harf olasılığı çift hassasiyette, eskiden float32'de 1e-38'in altı 0 oluyordu). Eski sütunlar aynı (4 basamak), yani eski koşular ve analizler değişmez. Koşu `analiz/tavan_ham.ipynb` (Qwen3-8B, test, SnapKV + Expected, 3 konum, 6 bütçe), analiz `analiz/tavan_ham_analiz.py` → `sonuclar/tavan_ham_cikti.txt`. Eleme eski ölçüyle (çift kümesi aynı); ayrım E eklenmeden, L_ham = log p0 − log p1. Aynı test seti tekrar kullanıldığı için sonuç keşif.

**Sonuç (koşu 4539289, `sonuclar/tavan_ham_cikti.txt`).** Yeniden üretim tam: 10 191 satırın hepsi `test.csv` ile aynı (4 basamakta fark 0, cevabı değişen satır 0).

- **Kökün gerçek güveni tavanın çok üstünde.** Tam önbellekte ayrım medyanı: kök 27,6 [22,0; 32,7], olumsuzluk 27,1, hal 10,3 [7,5; 14,0]. Eski ölçü üçünü 18,4'te kesiyordu.
- **Gizli kayıp var ama küçük.** Eski ölçüde kaybı tam 0 görünen kök bağlamları yuvarlanmamış ölçüde medyan %1–2 kaybediyor.

| H-A1 hal > kök, üst bütçe | SnapKV fark (p çift / p şablon) | Expected fark (p çift / p şablon) |
| --- | --- | --- |
| Eski ölçü (ön kayıtlı) | 0,034 (0,12 / 0,046) | 0,116 (< 0,001 / 0,003) |
| Yuvarlanmamış, göreli kayıp | −0,004 (0,54 / 0,38) | 0,080 (0,023 / 0,039) |
| Yuvarlanmamış, mutlak kayıp (log) | −2,23 (0,99 / 1) | −1,24 (0,93 / 0,85) |

- **Okuma:** Göreli kayıpta Expected'de hal > kök duruyor ama küçülüyor (0,12 → 0,08, şablon p 0,039). SnapKV'de fark yok. §25'teki tavansız ölçülerle aynı tablo.
- Mutlak kayıpta kök daha çok kaybediyor (log birimi 3 / 0,8–1,7), ama 27'den başladığı için cevap değişmiyor. Hal 10'dan başlıyor. Yani halin kırılganlığının bir kısmı "baştan sınıra yakın olmak" (madencilik kümelemesindeki bulguyla aynı yön). Ek mi, başlangıç güveni mi ayrımı token sayısı eşit kök çiftleriyle (açık madde 3) birlikte bakılmalı.
- H-A2 (olumsuzluk > kök) hiçbir ölçüde yok.
- **Rapora:** tavan sınırlılığı "giderildi, Expected sonucu küçülerek duruyor, SnapKV'de fark yok" diye yazılabilir.


## 28. H6 rastgele kelime kontrolü (keşif, 25–27 Kasım)

**Ön kayıtlı değil.** §25'te açık kalan ikinci madde (inceleme B8). `deney/koruma.py`'ye `rastgele` kuralı eklendi: `ekli_fiil` ile aynı sayıda token'ı kapsayan rastgele kelimeler (tohum bağlam yazısından, tekrarlanabilir), aynı mekanizmayla (kelimenin en yüksek puanı) korunuyor. `kelime` (bütün kelimeler) ikinci kontrol. Kuralların işaretlediği token oranı `sonuclar/koruma_rastgele_oran.csv`. Koşu `analiz/koruma_rastgele.ipynb` (Qwen3-8B, test, hal + kök + olumsuzluk, SnapKV + Expected, ~3,5 saat), analiz `analiz/koruma_rastgele_analiz.py` → `sonuclar/koruma_rastgele_cikti.txt`. Taban ve `ekli_fiil` satırları `koruma_test.csv` ile karşılaştırılarak doğrulanır.

**Sonuç (koşu 763b6d3, `sonuclar/koruma_rastgele_cikti.txt`; koşu üç oturumda, PC iki kez kapandı).**

- **İşaretlenen oran:** `ekli_fiil` bağlam token'larının medyan %19,6'sını işaretliyor (%2,5–22,7); `rastgele` aynı oranı; `kelime` %87,5. Yani kural "kelime düzeyi gruplama"ya yaklaşmıyor (inceleme şüphe 1).

| Kayıp azalması, kayıp(taban) − kayıp(kural), bütün bütçeler | SnapKV hal / kök | Expected hal / kök |
| --- | --- | --- |
| ekli_fiil | 0,045 / 0,009 | 0,136 / 0,016 |
| rastgele (aynı token sayısı) | −0,006 / −0,008 | −0,006 / −0,025 |
| kelime (bütün kelimeler) | −0,010 / −0,024 | 0,028 / −0,109 |

- **ekli_fiil − rastgele (eşli, hal):** SnapKV 0,041 [0,024; 0,075], Expected 0,103 [0,074; 0,181], şablon düzeyi p < 0,001. Kökte de ekli_fiil rastgeleden iyi (0,012 / 0,047): iğne fiili korunuyor.
- **Okuma:** H6 kazancı herhangi bir kelime kümesini bütün tutmaktan gelmiyor. Rastgele kelimeler ve bütün kelimeler kaybı azaltmıyor, kökte ve olumsuzlukta artırıyor. Kazanç kuralın seçtiği kelimelerden (hal ekli isim + çekimli fiil). İnceleme B8'deki "iğne tasarımına uygun" çekincesi duruyor: bu kelimeler tam olarak iğnenin taşıyıcıları. Doğal cümlelerle iğne seti hâlâ açık.
- **Tekrarlanabilirlik sorunu (bulundu, nedeni açık):** Taban satırları (`snapkv`, `expected`, `tam`, `ignesiz`) H6 koşusuyla bire bir aynı. `~ekli_fiil` satırları ilk oturumda (dosyanın ilk 17 258 satırı) bire bir aynı, sonraki iki oturumda bağlamların hemen hepsinde biraz farklı (iğne tutulma oranı en çok 0,05 farklı, p_doğru en çok 0,41; 1538 / 8856 satırda fark > 0,002). Toplam etki değişmiyor (0,045 / 0,136 iki koşuda aynı). Neden bulunamadı: zeyrek işaretlemesi sıra, hash tohumu ve büyük/küçük harf testlerinde (iğne + soru kelimeleri, bulutta) değişmedi; samanlık dosyaları bulutta yok. Olası nedenler: samanlık kelimelerinde ilk görülen biçime bağlı önbellek ya da kelime düzeyi eşit puanlarda topk eşitlik bozma. Karşılaştırma (ekli_fiil − rastgele) her bağlamda aynı oturumdan, adil. Kuralın sunumu için tekrarlanabilirlik kontrolü gerekir (aynı bağlamı iki ayrı oturumda koşmak).


## 29. Token sayısı ve başlangıç güveni: mevcut veriyle bakış (keşif, 27 Kasım; CPU)

**Ön kayıtlı değil.** 3. açık madde (inceleme B2) için yeni çift üretmeden önce mevcut veriye bakıldı (`tavan_ham.csv`, yuvarlanmamış ölçü, üst bütçe, çift başına).

| Grup | Fark token'ı (ort.) | Seçenek benzerliği (difflib) | Tam önbellekte ayrım, medyan [min; max] |
| --- | --- | --- | --- |
| hal | 1,38 | 0,86 | 9,2 [4,7; 25,0] |
| olumsuzluk | 1,41 | 0,90 | 27,6 [13,7; 37,2] |
| kök | 2,85 | 0,31 | 27,7 [7,3; 43,9] |

- **Olumsuzluk, token sayısı ve yüzey benzerliği bakımından halin eşi**, ama kırılgan değil (H-A2 hiçbir ölçüde yok). Yani "kısa ayırt edici parça kolay kaybolur" tek başına hal sonucunu açıklamıyor.
- **Asıl karışan değişken başlangıç güveni.** Hal tam önbellekte bile düşük güvenle başlıyor; öteki iki grupla neredeyse hiç örtüşmüyor (ayrım 8–16 aralığında 19 hal, 1 kök, 1 olumsuzluk çifti). Grup içinde göreli kayıp başlangıç güveniyle ilişkili değil (Spearman ρ hal 0,08 / −0,05, kök −0,04 / −0,18, olumsuzluk −0,25 / −0,03; Expected / SnapKV). Regresyonda log(ayrım_tam) eklenince Expected hal katsayısı 0,106'dan (p 0,02) 0,083'e iniyor ve anlamlılığı kayboluyor (p 0,17): örtüşme olmadığı için iki etki ayrılamıyor.
- **Sonuç:** Yeni çiftlerin hedefi yalnız "tek token farklı kök" değil, **halin güven aralığında (ayrım ~5–16) başlayan, tek token farklı hal dışı çiftler.** Literatür: Başar ve Bisazza (SIGTURK 2026) Türkçe minimal çiftlerde karakter, alt kelime ve biçimbirim sayısı farklarını regresyonla kontrol ediyor ve biçimbirim dengelemeyi öneriyor; yeni çiftler biçimbirim sayısında eşit, alt kelimede 1 farklı olmalı.

**Tekrarlanabilirlik: neden bulundu ve düzeltildi (27 Kasım, `sonuclar/tekrar_kontrol.txt`, `tekrar_kontrol2.txt`).** GPU tarafı belirlenimci: aynı bağlam iki kez koşunca bire bir aynı (yeni koşuyla da aynı). Fark işaretlemede: aynı bağlam, önceki bağlamlar işlendikten sonra 89 token farklı işaretleniyor (21 kelime; ör. "açılacaktı", "gönderildiler", "yapıldı" geçmişli çözümleyicide boş çözümleniyor). Neden **zeyrek 0.1.3'te bir durum hatası**: `SearchPath.initial` kök geçişinin ses özellikleri kümesini kopyalamadan kullanıyor, çözümleme sırasında küme değiştiriliyor ve sözlükteki kök kalıcı olarak bozuluyor (ayrıca lru_cache'li `calculate_phonetic_attributes` değiştirilebilir küme döndürüyor). Bulutta yeniden üretildi: 30 000 rastgele kelimeden sonra 18 deneme kelimesinin 10'u boş çözümleniyor. **Düzeltme:** `deney/ozellik.py` `zeyrek_yama()` (Cozumleyici ve cift_uret Denetci kurulurken çağrılır); yamalı sürümde aynı denemede değişen kelime yok, işaretleme geçmişe bağlı değil.
- **Etkisi:** H6 (§23) ve bu koşu, hatalı çözümleyiciyle yapıldı; işaretleme metnin işlenme sırasına bağlıydı ve bazı fiiller hiç işaretlenmedi. Etki büyüklükleri iki koşuda aynı çıktığı için sonuç yönü değişmez, ama kuralın kendisi artık farklı (daha çok fiil işaretler). Aynı çözümleyici `deney/ozellik.py` ile madencilik token özelliklerinde de kullanıldı (tek süreçte 432 000 token): oradaki biçimbilim özellikleri de büyük olasılıkla bozuk; biçimbilim katkısı (§25) küçük tahmin edilmiş olabilir. Yeniden üretim gerekir (CPU).


## 30. Tek harf farklı kök çiftleri: tarama (keşif, 27 Kasım)

**Ön kayıtlı değil.** §29'un sonucu: yeni çiftler tek token farklı olmalı ve halin güven aralığında başlamalı. `veri/sablon_kokmin.jsonl`: 18 şablon, 36 çift (`ana-kmin-*`), iki kök tek harf farklı, aynı uzunlukta, aynı ünlü uyumu ve aynı ek (kaleye/kuleye, adaya/odaya, dağdan/bağdan, tavana/tabana…). Hepsi test bölümü, test belgeleri. Tarama `analiz/kokmin_tarama.ipynb` (yalnız tam önbellek + iğnesiz), özet `analiz/kokmin_tarama_ozet.py`. **Seçim ölçütü koşudan önce yazıldı:** iki sürümde de fark_tok = 1, iğnesiz elemeden geçer, en az bir konumda K3, tam önbellek ayrımı (yuvarlanmamış, 3 konum ortalaması) ≤ 16. Seçilenler doğallık kontrolünden sonra sıkıştırma koşusuna gider.

**Tarama sonucu (27 Kasım, `sonuclar/kokmin_tarama_cikti.txt`, `kokmin_tarama_ozet.csv`, koşu bfd1eda).** Önceden yazılan ölçütten **yalnız 5 çift geçti** (010, 015, 028, 033, 035), test için az. Nedenleri: 36 çiftin yalnız 14'ü iki sürümde de tek token farklı; 5 çift tam önbellekte bile K3'ten geçmiyor (kale/kule ×3, sınır/sınıf, kuyu/kutu; ayrım 0,3–9); tam önbellek ayrımı medyanı 19,6 (hal 10,3, eski kök 27,6). İğnesiz elemede çıkan yok. Çift-konum düzeyinde (K3'ten geçen) örtüşme daha iyi: ayrım ≤ 16 olan 24 çift-konum, 16 çift, 12 şablon; fark_tok 1,46 (hal 1,41). Eski kökte aynı aralıkta 7 çift, fark_tok 2,86.

## 31. Güveni eşleşen kök çiftleriyle sıkıştırma koşusu (keşif, 27 Kasım; plan koşudan önce yazıldı, sonuç aşağıda)

**Ön kayıtlı değil; §30 ölçütünden sapma.** Emre'nin kararı (27 Kasım): 5 çift yerine 36 çiftin hepsi sıkıştırılır (koşu ~20 dk, aynı zahmet); 5 seçilen çift betimsel kalır. Notebook `analiz/kokmin_sikistirma.ipynb` (tam + iğnesiz + SnapKV + ExpectedAttention, 6 bütçe, 3 konum, yuvarlanmamış lp) → `sonuclar/kokmin_sikistirma.csv`. Analiz `analiz/kokmin_sikistirma_analiz.py` (koşudan önce yazıldı, sahte veriyle denendi); hal, eski kök ve olumsuzluk için `tavan_ham.csv` kullanılır (aynı model, aynı kod, aynı ölçü). Emre'nin doğallık kontrolünde H işaretlenen çiftler (`veri/kokmin_kontrol.csv`, dogal_mi) çıkarılır.

- **Doğallık kontrolü (Emre, 27 Kasım, koşudan önce, sonuçları görmeden):** 6 çift H (006, 008, 009, 017, 028, 036), 30 çift E. Kalan: K3'ten geçen 25 çift, 17 şablon; ayrım ≤ 16 aralığında 13 çift, 11 şablon. Seçilen 5 çiftten 028 çıktı, 4 kaldı.
- **Ana karşılaştırma:** tam önbellekte ayrım_ham ≤ 16 olan çift-konumlar (K3'ten geçen), üst bütçe (5120–7168), göreli yuvarlanmamış kayıp 1 − ayrım/ayrım_tam, çift başına ortalama. Hal > yeni kök, iki yöntem ayrı. Şablon düzeyinde tek yönlü Mann–Whitney ve şablon bootstrap %95 GA (medyan farkı).
- **Yan analizler:** bütün aralıkta aynı karşılaştırma (ve yeni kök > eski kök); yeni kök içinde güven ile kayıp (Spearman, ayrım ≤ 16 ve > 16 medyanları); regresyon kayıp ~ grup (temel yeni kök) + log ayrım_tam + fark_tok, çift-konum düzeyi, şablon kümeli SH; fark_tutulan (mekanizma); 5 seçilen çift (betimsel).
- **Okuma kuralı (önceden):** (a) Eşleşen aralıkta hal kaybı yeni kökten büyük (GA 0'ı dışlar, şablon p < 0,05) → hal kırılganlığı yalnız düşük başlangıç güveninden gelmiyor. (b) Fark yok (GA 0'ı içerir) ve yeni kök eski kökten belirgin çok kaybediyor → hal sonucu büyük ölçüde güven ve yüzey benzerliğiyle açıklanıyor, hal ekine özgü olduğu söylenemez. (c) Arada kalırsa kararsız olarak raporlanır. Güç sınırlı: eşleşen aralıkta ~16 yeni kök çifti, ~12 şablon. Test seti tekrar kullanıldığı için (§27–§30) her sonuç keşif.
- **Bilinen fark:** yeni kök çiftleri iki farklı anlamlı kelime (kale/kule), hal çiftleri aynı kökün iki eki. Eşleşen şey yüzey benzerliği, token farkı ve başlangıç güveni; anlam farkının türü eşleşmiyor.

**Sonuç (27 Kasım, `sonuclar/kokmin_sikistirma.csv`, `kokmin_sikistirma_cikti.txt`, koşu 22c33da; doğallık elemesiyle).** Yeniden üretim tam (216 tam önbellek satırı taramayla bire bir aynı). Üst bütçe, göreli yuvarlanmamış kayıp, çift medyanı:

| | hal | yeni kök | eski kök |
| --- | --- | --- | --- |
| Tam önbellek ayrımı (medyan) | 9,2 | 20,5 | 27,7 |
| SnapKV kaybı, bütün aralık | 0,081 | 0,055 | 0,085 |
| Expected kaybı, bütün aralık | 0,197 | 0,094 | 0,117 |
| SnapKV kaybı, ayrım ≤ 16 | 0,071 (37 çift) | 0,042 (13 çift) | |
| Expected kaybı, ayrım ≤ 16 | 0,197 | 0,155 | |

- **Ana karşılaştırma (önceden yazılan kurala göre): kararsız, (c).** Eşleşen aralıkta hal yeni kökten biraz fazla kaybediyor ama GA 0'ı içeriyor: SnapKV fark 0,029 [−0,048; 0,139], şablon p 0,028, çift p 0,17; Expected fark 0,042 [−0,170; 0,182], şablon p 0,14. (a) için GA'nın 0'ı dışlaması gerekiyordu; (b) için yeni kökün eski kökten belirgin çok kaybetmesi gerekiyordu, tersine biraz az kaybediyor (SnapKV −0,030, Expected −0,023). Güç düşük (13 çift, 11 şablon).
- **"Az emin başlayan her şey kırılgan" açıklaması desteklenmiyor.** Yeni kökler eski köklerden çok daha az emin başlıyor ama daha çok kaybetmiyor. Yeni kök içinde güven ile kayıp ilişkisiz (Spearman ρ SnapKV +0,07, Expected −0,06). Regresyonda log ayrım_tam katsayısı ~0 (SnapKV +0,036, p 0,32; Expected +0,002, p 0,95). Expected'da yeni kök içinde ayrım ≤ 16 olanların medyanı daha yüksek (0,160'a 0,089), ama ilişki sürekli ölçüde görünmüyor.
- **Regresyon (temel yeni kök, güven ve fark_tok kontrollü, şablon kümeli SH):** hal katsayısı SnapKV +0,094 (p 0,03), Expected +0,094 (p 0,065). Kontrolsüz: +0,075 (p 0,06) ve +0,097 (p 0,037).
- **Mekanizma:** üst bütçede fark token'larının önbellekte kalma oranı gruplar arasında benzer (%78–91; hal %84–90). Halin fazla kaybı "fark token'ı daha çok silindi" diye açıklanmıyor; kayıp fark token'ları büyük ölçüde tutulduğu hâlde oluşuyor (nedeni bu veriyle ayrılamıyor).
- **Önceden seçilen 4 çift (betimsel):** SnapKV medyan −0,05, Expected 0,135; çok az çift, yorum yok.
- **Rapor için okuma:** Expected'daki hal kırılganlığı (§15, §27) başlangıç güveniyle açıklanmıyor gibi görünüyor, ama güveni eşleşen karşılaştırma için çift sayısı yetersiz; sonuç kararsız. SnapKV'de hal ile eski kök aynı, yeni kök ikisinden de az kaybediyor; burada hal ekine özgü bir kırılganlık yok (§27 ile uyumlu). Hepsi keşif.


## 32. H6'yı düzeltilmiş zeyrek'le yeniden koşmak (27 Kasım)

§23 (ön kayıtlı H6) ve §28 (rastgele kontrol) zeyrek durum hatasıyla koşuldu (§29 sonu): kural bazı ekli kelimeleri ve fiilleri işaretlemedi. Bulutta deneme (`token_kayit` metinleri, basit token'layıcı): bir belge sıfırdan işaretlenince ekli_fiil 708 token, yamasız çözümleyicide aynı belge 685 (sıfırdan) ve 15 belgeden sonra 624 token işaretliyor; yamalıda ikisi de 708. Notebook `analiz/koruma_yamali.ipynb` aynı deneyi (test, hal + kök + olumsuzluk, SnapKV + Expected, 3 konum, 6 bütçe) yamalı kuralla tekrarlar: kurallar ekli_fiil, ekli, rastgele; çıktı `sonuclar/koruma_yamali.csv`. Taban satırları eski koşuyla aynı olmalı. Analiz: ön kayıtlı `koruma_test_analiz.py` değiştirilmeden, ayrıca `koruma_rastgele_analiz.py` (artık hangi kuralların koşulduğunu veriden okuyor; eski çıktı aynı). Ön kayıt hatalı araçla koşulduğu için, yeniden koşu ön kaydın uygulanması olarak raporlanır; eski sonuç ve fark birlikte verilir.

**Sonuç (`sonuclar/koruma_yamali.csv`, `koruma_yamali_test_cikti.txt`, `koruma_yamali_rastgele_cikti.txt`; koşu 5faaefd, bir kez PC kapandı, kaldığı yerden devam etti).** Taban satırları H6 koşusuyla bire bir aynı (9 717 satır, fark 0); kural satırlarının %40–46'sı değişti. Yamalı kural bağlam başına token'ların %20,5'ini işaretliyor (eskisi %19,3). **H6 yine doğrulandı (Holm 2):** hal kayıp azalması SnapKV 0,035 [0,027; 0,057] (eskisi 0,045), Expected 0,134 [0,078; 0,203] (eskisi 0,136); medyan kayıp SnapKV 0,35 → 0,30, Expected 0,41 → 0,30. Kök ve olumsuzluk betimsel sonuçları aynı yönde (olumsuzlukta yardım yok; ekli kuralı Expected'da olumsuz eğilimi artırıyor, −0,19). **Rastgele kontrol (§28) de aynı:** kayıp(rastgele) − kayıp(ekli_fiil), hal: SnapKV 0,045 [0,026; 0,049], Expected 0,102 [0,064; 0,191], şablon p < 0,001; rastgele kelimeler hal kaybını azaltmıyor (0,349 → 0,336, 0,408 → 0,426). Raporda yamalı sayılar kullanılmalı; eski koşu ve hata dipnotta.

## 33. Madencilik özellikleri düzeltilmiş zeyrek'le yeniden üretildi (27 Kasım; CPU, bulut)

`deney/ozellik.py` (zeyrek_yama ile) keşif ve doğrulama token özelliklerini yeniden üretti (`sonuclar/token_ozellik*.csv.gz`). Çözümlenemeyen kelime token'ı %5,6'dan %2,7'ye indi; kelime satırlarının ~%5'inde kök / sözcük türü / ek sayısı değişti, hal eki işareti %0,2, olumsuzluk %0,1. `analiz/madencilik.ipynb` baştan çalıştırıldı (önce eski özelliklerle ayrı bir kopyada koşuldu: repodaki sonuçlar bire bir çıktı, yani ortam aynı). **Sonuçlar değişmedi, biçimbilim katkısı biraz arttı:** doğrulamada AUC kazancı (+biçimbilim − +yüzey, ağaç) SnapKV 0,0021 → 0,0023 [0,0014; 0,0031], Expected 0,0132 → 0,0145 [0,0137; 0,0153], Knorm 0,0206 → 0,0244 [0,0233; 0,0256]. Konum ve yüzey sonuçları aynı. Apriori: atılma kuralı SnapKV 27 → 32, Expected 32 → 36, hepsi doğrulamada kaldıraç > 1 (Spearman 0,87 / 0,94). Hal eki atılma oranları ±0,005 (ayrılma > yönelme aynı: SnapKV 0,637 / 0,528, Expected 0,662 / 0,490). Kümeleme ve hata sınıflandırması (bölüm 6–7) token özelliği kullanmıyor, değişmedi.

## 34. B8: H6 kuralı doğal iğne cümleleriyle (keşif, 27 Kasım; plan koşudan önce yazıldı; koşu 30 Kasım, 31c22e4)

**Neden:** Bağımsız inceleme B8: şablon iğneler "{özne} {yer+ek} {fiil}" biçiminde; `ekli_fiil` ekli kelimeyi ve fiili koruduğu için iğnenin çoğunu koruyor. Öneri: TBMM'den alınmış doğal cümlelerle bir iğne seti. Rastgele kontrol ve işaretleme oranı §28/§32'de yapıldı; bu bölüm üçüncü öneri.

**Çiftler:** `veri/sablon_dogal.jsonl` (`ana-dgl-*`). Her şablon tek bir gerçek TBMM cümlesi (kaynak belge `kaynak_belge` alanında, keşif ya da doğrulama belgesi); v1 özgün cümle, v2'de yalnız kritik kelimenin eki -e → -den çevrildi (hastanelere/hastanelerden sevk edilerek, kurumlara/kurumlardan aktarılmıştır, yurt dışına/dışından göç etti...). İyelikli isimlerde ek elle verildi (`w1`/`w2`, zeyrek denetler). 1. parti: buluttaki metinlerden (belge başına ilk 8 000 token) 13 çift; deyimler (ortaya çıkmak, meydana gelmek), iki yönü anlamlı olmayanlar ve cümlenin başka yerinde cevabı ele verenler elendi. 2. parti (28 Kasım, `ana-dgl-s14`–`s42`, 29 çift): keşif belgelerinin tam metni Emre'nin laptopunda `deney/tbmm_indir.py`'nin `oku/coz/temizle` işlevleriyle yeniden indirildi (54/54 belgenin kelime sayısı künyedekiyle aynı), `analiz/dogal_aday.py` bulutta çalıştı → `sonuclar/dogal_aday.csv` (6 668 aday). Önce güçlü aktarma/hareket fiilleri (sevk, nakil, aktar, transfer, taşı, gönder, ilet, yönlendir, götür, dön, gel...) ve kritik kelimenin yakınında karşı hal ekli başka kelime olmayanlar süzüldü, sonra cümleler tek tek okundu. Elenenler: deyimler (sıra ...'e geldi, peşkeş çekildi), çevrilince anlamsızlaşanlar, cümlenin başka yerinde cevabı ele verenler (orada, burada, ...'den ...'e). 20 çiftte -e, 9 çiftte -den özgün (o 9 çiftte v2 özgün cümle, v1'de ek -den → -e çevrildi; `fiil_yonu` = özgün ek). Altı cümlede konuşmacı ön eki ya da sondaki alıntı/soru kısmı atıldı (şablonun `not` alanında). zeyrek 41/42 tamam; tek uyumsuz `hâkimliklerine` (zeyrek â'yı tanımıyor, `hakimliklerine/-den` ile denetlendi: tamam). Doğal olmayanlar şablonda `cikar` ile işaretlenir. Bilinen sınır: özgün cümleyi model eğitimde görmüş olabilir; 9 çiftte özgün sürüm v2 olduğu için bu yön dengesi kısmen sağlandı, iğnesiz eleme ön yargıyı yakalar.

**Koşu:** `analiz/dogal_koruma.ipynb`: belge ataması (test belgeleri; iğne kendi kaynak belgesine konmaz), token birleşimi tutmayan bağlam çıkarılır, SnapKV + Expected, 3 konum, 6 bütçe, kurallar ekli_fiil + rastgele → `sonuclar/dogal_koruma.csv`; kuralın iğne token'larının ne kadarını işaretlediği → `sonuclar/dogal_koruma_kapsam.csv` (doğal ve şablon iğneler, orta konum).

**Analiz (`analiz/dogal_koruma_analiz.py`, sahte veriyle denendi):** ön işleme test_analiz.py ile aynı; birincil ölçü H6 ile aynı (yuvarlanmış, bütün bütçeler, çift başına kayıp(taban) − kayıp(ekli_fiil)); yanında yuvarlanmamış ölçü ve üst/alt bütçe. Karşılaştırma: §32'deki şablon hal çiftleri.

**Okuma kuralı (önceden):** (a) Doğal çiftlerde taban − ekli_fiil > 0 ve GA 0'ı dışlar, ayrıca rastgele − ekli_fiil > 0 ve GA 0'ı dışlar → kuralın kazancı şablon biçimine bağlı değil. (b) Doğal çiftlerde kazanç ~0 (GA 0'ı içerir) ama şablonda var → H6 kazancı büyük ölçüde iğne biçiminden geliyor; raporda sınırlılık. (c) Arada (kazanç var ama rastgeleden ayrılmıyor ya da yalnız bir yöntemde) → kısmi, öyle raporlanır. Güç: iki partiyle 42 çift (elemelerden sonra daha az); orta-büyük etkiler (Expected, şablonda 0,13) görülebilir, SnapKV'nin küçük etkisi (0,035) muhtemelen görülemez.

**Sonuç (30 Kasım, koşu 31c22e4, `sonuclar/dogal_koruma_cikti.txt`).** 42 doğal çift koşuldu; doğallık işaretleri (Mert) koşudan sonra gelecek, H çıkan çiftler analizden atılıp tablo yeniden üretilecek (cift_uret `cikar` çiftleri listede tuttuğu için kimlik ve belge ataması değişmez). İğnesiz elemede çıkan yok. K3'ten 22 doğal çift geçti (s01–04, 06–09, 13, 14, 16, 19, 22, 25, 30–33, 35, 36, 39, 40); tam önbellek ayrım medyanı 8,8 (şablon 9,7). Kayıp farkı, bütün bütçeler, çift medyanı, yuvarlanmış ölçü [%95 GA]:
- SnapKV: taban − ekli_fiil 0,019 [0,002; 0,059], rastgele − ekli_fiil 0,012 [0,002; 0,035] (şablon 0,035 ve 0,045). İkisi de 0'ı dışlıyor → (a), etki şablonun yarısı kadar.
- Expected: taban − ekli_fiil 0,038 [0,000; 0,074] (p .10; yuvarlanmamış [−0,002; 0,070]), rastgele − ekli_fiil 0,049 [0,016; 0,079] (şablon 0,134 ve 0,102). Kural rastgeleden ayrılıyor ama tabana karşı GA sınırda; büyüklük şablonun ~üçte biri. Rastgele koruma doğal iğnede tabandan biraz kötü (−0,019, p .06).
- Kapsam: kural doğal iğnenin token'larının %33'ünü işaretliyor (şablonda %57; doğal iğne medyan 45 token, şablon 10); kritik kelime her iki kümede ~%98–99 işaretli. Taban kaybı doğal iğnede daha yüksek (SnapKV 0,49, Expected 0,51; şablon 0,35/0,41).
**Okuma: (c) kısmi.** Kural doğal cümlelerde de kaybı azaltıyor ve rastgele korumadan iyi (iki yöntemde de); kazanç şablona özgü değil. Ama Expected'deki büyük şablon etkisi (0,13) doğal iğnede ~0,04'e iniyor, yani H6'nın büyüklüğünün bir kısmı kısa şablon biçiminden (kuralın iğnenin çoğunu kapsaması) geliyor. Rapor cümlesi: "Gerçek TBMM cümleleriyle yapılan keşif testinde kural kazancı yön olarak sürdü ve rastgele korumadan ayrıldı, ancak etki şablonlu iğnelere göre belirgin biçimde küçüktü (22 çift)." Keşif; aynı test belgeleri; 22 çift.

**Doğallık elemesiyle (13 Aralık, `sonuclar/dogal_koruma_cikti_dogal.txt`; 42 çiftlik çıktı `dogal_koruma_cikti.txt` olduğu gibi kaldı).** Doğallık kontrolü koşudan sonra geldi: 12 şablon H (s07, s09, s10, s11, s12, s21, s24, s25, s28, s31, s33, s38; gerekçeler şablonun `cikar` alanında), 30 E. Koşu yeniden yapılmadı; `dogal_koruma_analiz.py` H şablonları `sablon_id` ile çıkarır (`--hepsi` ile eski çıktı). K3'ten geçen doğal çift 22 → 17 (ayrım medyanı 8,2). Yuvarlanmış ölçü, bütün bütçeler:

| | taban − ekli_fiil | rastgele − ekli_fiil |
| --- | --- | --- |
| SnapKV doğal (17) | 0,019 [−0,003; 0,059], p 0,02 | 0,013 [0,001; 0,035], p 0,027 |
| Expected doğal (17) | 0,045 [−0,004; 0,087], p 0,21 | 0,056 [−0,006; 0,085], p 0,027 |

- Etki büyüklükleri 42 çiftlik analizle aynı (SnapKV 0,019, Expected 0,038 → 0,045); güven aralıkları genişledi. Okuma kuralına göre yine **(c) kısmi**: yön her yerde kural lehine, ama yalnız SnapKV'de kural − rastgele GA'sı 0'ı dışlıyor. Şablondaki etkiye göre küçük (Expected 0,134). Kapsam tablosu (iğnenin %33'ü işaretleniyor) 42 çiftin hepsinden.


## 35. Proje değerlendirmesinin ardından: olumsuzluk etiketi, keşif sıklıkları, duyarlılıklar (14 Aralık; CPU, bulut)

**Neden:** Bağımsız bir proje değerlendirmesi (iki sürüm, 14 Aralık) şunları işaretledi: (1) simülasyondaki üç tutanakta olumsuzluk işaretli 164 kelime kullanımının 61'i aslında -ma/-me isim-fiili (ödeme, açılma, barınma, satmaya, olmam); (2) Tablo 4'teki kaldıracın hangi evren ve taban oranla hesaplandığı; (3) doğrulama sıklıklarının doğrulama belgelerinin kendisinden sayılması; (4) 14 test çiftinin bir sürümünün eğitim/geliştirme çiftlerindeki bir cümleyle aynı olması; (5) aykırı belgelerin etkisinin ölçülmemesi; (6) simülasyonun payda bilgisi ve çift tıklayınca açılmaması.

**Olumsuzluk etiketi.** Doğrulandı: zeyrek eşit ekli çözümlemelerde -ma/-me kelimelerine çoğu zaman önce Neg+Imp / Neg+Opt öneriyor, `ozellik.py` ilkini alıyordu. Bütün belgelerde olumsuzluk işaretli kelime kullanımlarının ~%47'sinin eşit uzunlukta olumsuzluksuz (Inf2) bir çözümlemesi var (keşif 1 334 / 2 847, doğrulama 1 107 / 2 313); simülasyon belgelerinde 23/63 ve 14/51 değerlendirmeyle bire bir aynı, üçüncüde 26/50 (değerlendirme 24). `deney/ozellik.py` eşitlik kuralı: en az ek → olumsuzluksuz → isim-fiilli (Inf2) → `str` (süreçten bağımsız sıra). `analiz/olumsuzluk_duzelt.py` yalnız eski dosyada olumsuzluk taşıyan kelimelerin satırlarını yeni çözümlemeyle değiştirir (tam yeniden üretim zeyrek'in eşitlik sırası süreçten sürece değiştiği için ~13 bin ilgisiz kök/pos farkı yaratıyordu; vazgeçildi). Sonuç: olumsuzluk ekli token keşifte 3 749 → 2 059, doğrulamada 2 976 → 1 619; olumsuz kelime token'ı 9 456 → 5 751 ve 7 790 → 4 651; hal eki token'ı biraz arttı (ödemeye → yönelme). Kelime başına önce/sonra: `sonuclar/madencilik/olumsuzluk_duzeltme.csv`. **Elle denetim** (üç simülasyon belgesi, kalan 101 olumsuzluk işaretli kelime, bağlamıyla): 100'ü gerçek olumsuzluk, 1 hata (soyadı "Sönmez"). Bilinen bedel: olumsuz emir kipi isim-fiil sayılıyor (tbmm-28-4-117'de alıntıdaki "Üretme, yatırım yapma").

**Keşif sıklıkları.** `analiz/siklik_kesif.py`: doğrulama dosyasında `kelime_sikligi` ve `token_sikligi` keşif belgelerinden sayılan sayaçla yeniden yazıldı (`siklik_kaynagi = kesif`). 335 626 kelime token'ının 312 596'sı değişti; 73 535 kelime token'ı ve 2 093 token keşifte hiç geçmiyor (sıklık 0). `ozellik.py`'ye `--siklik_klasor` eklendi.

**Madencilik yeniden koşuldu** (`analiz/madencilik.ipynb`, sklearn 1.10, mlxtend 0.25). Konum setinin AUC'leri bire bir aynı (ortam aynı). Değişenler:
- Sınıflandırma (ağaç, doğrulama AUC): + yüzey SnapKV 0,865 → 0,867, Expected 0,886 → 0,896, Knorm 0,806 → 0,834 (keşif sayacıyla doğrulama sıklıkları eğitimle aynı ölçekte); + biçimbilim 0,867 → 0,868, 0,900 → 0,903, 0,831 → 0,844. **Biçimbilim kazancı küçüldü ama GA yine sıfırın üstünde:** SnapKV 0,0023 → 0,0011 [0,0004; 0,0018], Expected 0,0145 → 0,0073 [0,0067; 0,0079], Knorm 0,0244 → 0,0098 [0,0091; 0,0105]. Doğruluk 0,791 / 0,819 / 0,764.
- Apriori: SnapKV 32 kural (30 biçimbilimli), Expected 36 → 34 (32); hepsi doğrulamada kaldıraç > 1; Spearman 0,87 → 0,914, 0,94 → 0,975. **Olumsuzluk kuralları listeden çıktı:** olumsuzluk ekli kelime token'ı artık %0,54 (keşif), "orta & olumsuzluk" desteği 0,0046 < 0,005. Koşula doğrudan bakınca etki büyüdü: Expected orta & olumsuzluk güven 0,813 / 0,773 (kaldıraç 1,50 / 1,44; eskiden 0,77 / 0,71), SnapKV 0,705 / 0,624 (1,32 / 1,17). Yeni Expected kuralı: hal = ayrılma & orta & ekte (1,36 / 1,35).
- Hal tablosu: -e satırları biraz arttı (SnapKV doğrulama 0,528 → 0,533, Expected 0,490 → 0,504); -den aynı, sıra aynı.
- Kümeleme, hata sınıflandırması, aykırı belgeler, tam yanlış: değişmedi.
- `analiz/rapor.ipynb` yeniden koşuldu: 13 analiz çıktısı yine aynı; t3, t4, siniflandirma, onem, hal_atilma, token_haritasi_ozet güncellendi (Expected kök tutuldu/ek atıldı %10,7 → %10,8, tersi %10,0 → %9,9).

**Kaldıraç evreni.** `islemler()` yalnız kelime token'ları (`tur == "kelime"`); taban o bölümün kendi kelime token'larında (doğrulama Expected 0,537, SnapKV 0,534). 0,706 / 0,537 = 1,315 → eski tablodaki 1,32 doğruydu; değerlendirmenin 0,522'si bütün token'ların oranı. Rapora evren ve iki taban yazıldı.

**Ön kayıtlı token testleri yeni etiketle** (`analiz/token_dogrulama_duzeltilmis.py` → `sonuclar/token_dogrulama_duzeltilmis.txt`; kod `deney/token_dogrulama.py` aynı). Doğrulama: H-T1 −0,097 (aynı), H-T2 SnapKV olumsuzluk −0,022 → −0,038 [−0,066; −0,010], p_Holm 0,002; H-T3 Expected −0,052 → −0,115 [−0,130; −0,100], 47/48; H-T4 −0,085 → −0,079; H-T5 −0,050 → −0,050. Beşi yine doğrulandı; olumsuzluk etkisi doğru etiketle **büyüdü**. Ön kayıt sapması `notlar/token_onkayit.md` S2.

**Aykırı belgeler** (`analiz/aykiri_duyarlilik.py` → `sonuclar/madencilik/aykiri_duyarlilik.{csv,txt}`): 6 belge (4 keşif, 2 doğrulama) çıkarılıp aynı hiperparametrelerle yeniden eğitim/ölçüm. AUC farkı en çok 0,003 (Expected konum 0,835 → 0,838); biçimbilim kazancı 0,0011 / 0,0073 / 0,0098 → 0,0009 / 0,0068 / 0,0096; Apriori 32 / 33 kural, Spearman 0,88 / 0,97, hepsi kaldıraç > 1; H-T1–H-T5 keşif ve doğrulamada yine doğrulandı. Sonuç aykırı belgelere bağlı değil.

**Ortak cümleler** (`analiz/ortak_cumle_duyarlilik.py` → `sonuclar/ortak_cumle_duyarlilik.txt`): 14 test çifti (11 kök, 3 hal) bir cümleyi eğitim/geliştirme çiftleriyle paylaşıyor. Çıkarılınca ön kayıtlı ölçüyle H-A1 Expected 0,116 → 0,126 [0,049; 0,202], p_Holm 0,011 (doğrulandı); SnapKV 0,034 → 0,061 [−0,010; 0,133], p_Holm 0,20 (zayıf); H-A3 aynı; H-A2 SnapKV işareti +0,013'e döndü (zayıf). Yuvarlanmamış ölçü: Expected 0,089 [−0,002; 0,179], şablon p 0,033; SnapKV 0,024. Kök 25 çifte indiği için (eşik 30) duyarlılık analizi. H-A1 bu çiftlere bağlı değil.

**Simülasyon:** belge JSON'ları yeni etiketle yeniden üretildi (olm-002 belgesinde 30 işaret kalktı, 7'si hal eki oldu); bütün veri sayfaya gömüldü (tek dosya, `file://` ile açılıyor, ağ isteği yok); genel satıra payda notu (iğnesiz elemeden geçen bütün çiftlerin sürüm × konum bağlamları, H-A1'in K3 örneklemi değil). Kaynak `/mnt/project-files/sunum/simulasyon/` (`hazirla.py`, `tek_dosya.py`).

**Rapor:** duzelt.py beşinci tur (yeni sayılar, etiket kuralı ve elle denetim yöntem olarak, keşif sıklıkları, lift evreni, aykırı ve ortak cümle duyarlılığı, Bölüm 5.2'deki Şekil 2 atfı, eksik Şekil 1/5/9 atıfları, 2.5'te özgün katkı). 26 sayfa.

## 36. İkinci değerlendirme: K3 kararı, alt küme eşiği, demo kararı (16 Aralık; CPU, bulut)

**Neden:** Aynı bağımsız değerlendirmenin 16 Aralık sürümü (89/100, 798d30b arşivi üzerinden) iki karar uyumsuzluğu ve birkaç teslim notu işaretledi. Ön kayıt tarafı `ana_deney_kayit.md` Sapma 1'de.

**K3 tam önbellek kararı.** Kod `cevap == "dogru"` (en büyük olasılık) kullanıyordu; plan en yüksek olasılık 0,5 altını kararsız sayıyor. Düzeltildi: `test_analiz.py`, `llama_analiz_atla.py`, `llama_kesif_esiksiz.py`, `duyarlilik_tavan.py`, `tavan_ham_analiz.py`, `kokmin_sikistirma_analiz.py`, `dogal_koruma_analiz.py`, `bolme_analiz.py`, `madencilik.py` (kümeleme ve hata sınıflandırması). Etkilenen tam önbellek bağlamı: test 1 (ana-hal-100/v2/orta), Llama 44, Qwen3-4B 22, İngilizce 7, bölme 16, kuru koşu 5, doğal 0. Yeniden koşulan 20 analiz çıktısı + `rapor.ipynb` (13 çıktı yine bire bir) + madencilik kümeleme ve hata hücreleri. Önce bütün çıktıların eski kodla bire bir üretildiği doğrulandı; farklar yalnız bu düzeltmeden.
- H-A1 Expected 0,116 → 0,135 [0,055; 0,197], p_Holm 0,00075; SnapKV 0,034 (zayıf). Yuvarlanmamış Expected 0,080 → 0,100 (şablon p 0,03); p_doğru düşüşü 0,015 (şablon p 0,046), SnapKV 0,005. Tavanda hal %7,2.
- Ortak cümleli 14 çift çıkarılınca: Expected 0,135, p_Holm 0,006, ama kök 25 çift → **betimsel** (eşik artık alt kümede sayılıyor); yuvarlanmamış 0,104 (şablon p 0,022).
- Güven eşleşmesi (13 yeni kök): SnapKV 0,029 [−0,048; 0,139], Expected 0,085 [−0,142; 0,191]; regresyon hal +0,095 (SnapKV p 0,029, Expected p 0,064).
- H5, H6 neredeyse aynı: H6 SnapKV 0,035 [0,023; 0,057], Expected 0,134 [0,078; 0,203]; rastgele − kural SnapKV 0,043, Expected 0,102. Doğal set aynı.
- Llama: kök 22 → 21; birincil hepsi betimsel (H-A1 0,08 / 0,13; H-A3 −0,31 / −0,49 değişmedi). Qwen3-4B: olumsuzluk 32 → 31; H-A3 −1,52 / −1,01 doğrulandı. İngilizce: hal 42 → 41; H-A1 0,076 / 0,075 doğrulandı (p_Holm 0,041), H-A3 −0,43 / −1,29 doğrulandı.
- Kümeleme k = 3: dikkat çeken küme 18 çift, 15'i hal (Holm p < 0,001), tam önbellekte karşıya 0,26; kök çiftleri büyük "unutma" kümesinde toplanıyor (68'in 29'u, Holm p 0,001). k-means–Ward ARI k = 2'de 0,52, k = 3'te 0,28; grupla ARI 0,02–0,07.
- Hata sınıflandırması (12 216 / 7 584 bağlam): doğru değil PR-AUC 0,753 → 0,779 (+ek türü); karşı 0,027 → 0,040 (pozitif %1,6).

**Not defteri.** `analiz/dogrulama.ipynb` özellik üretim hücresine `--siklik_klasor sonuclar/token_kayit` eklendi (tek başına çalıştırılınca eski davranış geri gelmesin).

**Değerlendirmenin öbür notları (rapor ve sunuma yansıtıldı):** sınıflandırmadaki "konum" tabanı kelime başını da içeriyor ("belge konumu + kelime başı"; salt belge konumu Knorm 0,6455, Expected 0,8337, SnapKV 0,8534); iç çapraz doğrulamada sıklıklar katlama ayrımından önce sayıldı (iç skorlar biraz iyimser olabilir, doğrulama ayrı); etiket denetimi yalnız işaretli kelimelere bakıyor (kaçan olumsuzluk ölçülmedi), olumsuz emir isim-fiil sayılıyor; "karşı" hedefinde sınıflandırıcı ters okumayı yakalayan bir araç değil. Simülasyonun kararı artık analizden geliyor (ana-hal-155'te 7 ayar 0,5001 / 0,4999 yüzünden "kararsız" görünüyordu).
