# Sıkıştırma Eki Siler mi?

**Türkçede KV Önbellek Hatalarının Veri Madenciliğiyle Analizi** · Veri Madenciliği dersi projesi · 2 kişi · Ekim–Aralık 2026

> **Durum (30 Ekim 2026):** Pilot bitti ve geçti. Temiz TBMM samanlıklarıyla tekrar yapıldı. Token düzeyi ön kayıtlı doğrulama 5/5 hipotezde tuttu. Ana deney kodu (`deney/ana.py`) ve 201 çiftlik şablon taslağı hazır ([karar notu](notlar/ana_altyapi.md)).
> **K2 geçti (30 Ekim):** tek ön doldurma kvpress ile bit düzeyinde aynı (240/240 koşul). Kuru çalışmada yeni bir yatkınlık bulundu: bilgi azalınca model soruda **önce anılan** seçeneğe kayıyor. Soru metni artık iki kelime sırasıyla soruluyor (karar notu bölüm 8, A4).
> **Soru sırası kontrolü (2 Kasım):** önce anılan seçenek yatkınlığı gerçek ve hal ekinde tam önbellekte bile var. Dengelenince pilottaki "-den → -e" yönü kayboluyor ve sıkıştırma hal ekinde tam önbelleğin üstüne "karşı" eklemiyor (karar notu bölüm 9).
> **Soru biçimi (2 Kasım):** seçenekler artık iğnenin tam cümlesi ("A) Sevkiyat depoya yapıldı."). Tam önbellekte hal eki 20/20 (p 0,94), olumsuzluk 20/20; soru sırası yatkınlığı yok (karar notu bölüm 10, A5).
> **Şu anki iş:** şablonların gözden geçirilmesi (`veri/sablon_kontrol.csv`), ana deney ön kaydı. TÜBİTAK 2209-A son tarihi 11 Kasım.
> **Sıradaki:** belge ataması, ana deney ön kaydı (3. hafta).

Büyük dil modelleri uzun bir metni okurken her token için bir "anahtar–değer" (KV) kaydı tutar. Bellek yetmeyince bu önbellek sıkıştırılır, yani kayıtların bir kısmı atılır. Bu projede iki soruya cevap arıyoruz:

1. Sıkıştırma, Türkçede anlamı değiştiren ekleri ("ödendi / ödendi**me**di", "depo**ya** / depo**dan**") siliyor mu?
2. Sıkıştırma hataları, genel göstergelerin (bütçe, konum, ne kadarının tutulduğu) ötesinde biçimbilimsel özelliklerle açıklanabiliyor mu?

---

## İçindekiler

1. [Yöntem](#1-yöntem)
2. [Şu ana kadar ne yaptık](#2-şu-ana-kadar-ne-yaptık)
3. [Bulgular (pilot)](#3-bulgular-pilot)
4. [Yol haritası: 8 hafta](#4-yol-haritası-8-hafta)
5. [Haftalık ayrıntı](#5-haftalık-ayrıntı)
6. [Ana deney tasarımı](#6-ana-deney-tasarımı)
7. [Veri madenciliği planı](#7-veri-madenciliği-planı)
8. [Zaman ve bellek tasarrufu](#8-zaman-ve-bellek-tasarrufu)
9. [Riskler, tedbirler ve B planları](#9-riskler-tedbirler-ve-b-planları)
10. [Projeyi öne çıkaracak noktalar](#10-projeyi-öne-çıkaracak-noktalar)
11. [Açık sorular](#11-açık-sorular)
12. [Klasörler, kurulum, çalışma düzeni](#12-klasörler-kurulum-çalışma-düzeni)
13. [Kaynaklar](#13-kaynaklar)

---

## 1. Yöntem

**Minimal çift ve iğne.** Her çiftin iki sürümü var ve aralarındaki tek fark bir ek:

| Kategori | v1 | v2 | Soru |
| --- | --- | --- | --- |
| Olumsuzluk | Fatura mart ayında ödendi. | Fatura mart ayında ödenmedi. | Ödendi mi, ödenmedi mi? |
| Hal eki | Sevkiyat depoya yapıldı. | Sevkiyat depodan yapıldı. | Depoya mı, depodan mı? |
| Kök (kontrol) | Toplantı Bursa'da yapıldı. | Toplantı Bolu'da yapıldı. | Bursa'da mı, Bolu'da mı? |

**Kök kategorisi bir kontroldür:** iki sürümde ek aynı, fark kökte. Ek kategorilerinde görülen bir hata kökte görülmüyorsa "eke özgü" demektir.

Bu cümle ("iğne"), uzun bir TBMM tutanağının ("samanlık") içine saklanır.

**Sıkıştırma.** Model Qwen3-8B, bağlam 8K token. Önbellek [kvpress](https://github.com/NVIDIA/kvpress) ile sıkıştırılır (SnapKV, StreamingLLM; ana deneyde daha fazlası). Soru, sıkıştırmadan **sonra** sorulur. Böylece sıkıştırma yöntemi soruyu görerek "kopya çekemez".

**Üç seçenekli soru (pilottan sonra benimsendi).**

```
Soru: Fatura mart ayında ödendi mi, ödenmedi mi?
A) ödendi   B) ödenmedi   C) Metinde bu bilgi yok
```

Cevap üç gruptan birine girer. Bunlar gözlenen davranıştır, mekanizma değil (GPT değerlendirmesi, 2 Kasım):

| Cevap | Anlamı |
| --- | --- |
| **doğru** | Model doğru sürümün cevabını seçti (bilgiyi kullanmış ya da tahmin etmiş olabilir) |
| **karşı** | Model öbür sürümün cevabını seçti. Nedeni (ek kaybı, soru sırası, model yatkınlığı) ayrıca sınanır |
| **yok** | Model bilginin metinde olmadığını söyledi (bilgi erişilemez ya da kullanılamaz olabilir) |

A/B iki sırayla sorulur, olasılıkların ortalaması alınır. Yalnızca harf token'larının olasılığına bakılır, model serbest metin üretmez.

**Kayıt.** Her çalıştırmada iğnenin, ayırt edici token'ların ve sonrasının önbellekte ne kadarının tutulduğu katman katman kaydedilir (`igne_tutulan`, `fark_tutulan`). Bunlar sonradan madencilik özelliği olur.

**Ön kayıt.** Eşikler ve okuma kuralları deneyden **önce** [`notlar/kararlar.md`](notlar/kararlar.md) ve [`notlar/kararlar_ek.md`](notlar/kararlar_ek.md) dosyalarına yazıldı. Sonuçlar görüldükten sonra yapılan her değişiklik [`notlar/pilot_karari.md`](notlar/pilot_karari.md)'de gerekçesiyle ve "sonradan" etiketiyle duruyor.

---

## 2. Şu ana kadar ne yaptık

| Tarih | İş | Çıktı |
| --- | --- | --- |
| 18–19 Ekim | Proje önerisi, literatür taraması (44 çalışma), başlık hocadan onaylandı | Öneri ve literatür dokümanları |
| 20–23 Ekim | 4090'lı laboratuvar bilgisayarı ("Korkut") kuruldu; kvpress + Qwen3-8B, ilk deneme | `deney/smoke.py` (8K'da 18,4 GB) |
| 26 Ekim | Karar günü: 5 karar (puanlama, şablon sayısı, iğnesiz kontrol, pilot eşikleri, dosya biçimi) | `notlar/kararlar.md` |
| 26 Ekim | Token sorunu bulundu: Qwen3 "-ma/-me" ekini hiçbir zaman ayrı token yapmıyor. Ölçü birimi `fark_tutulan` oldu | `deney/token_ek.py`, `notlar/kararlar_ek.md` |
| 26 Ekim | Keşif: model kelimeyi serbest yazınca sıkıştırma kelimeyi bütünüyle kaybettiriyor | `deney/model_ayir.py` |
| 30 Ekim | **Pilot:** 990 çalıştırma + pozitif kontrol (120) | `sonuclar/pilot.csv`, `analiz/pilot.ipynb` |
| 30 Ekim | **Hedefli silme:** seçilen token'ları elle silip nedensellik testi (420 çalıştırma) | `deney/hedefli_sil.py`, `analiz/hedefli.ipynb` |
| 30 Ekim | **Üç seçenekli soru** denemesi (690 çalıştırma) | `deney/uc_secenek.py`, `analiz/uc_secenek*.ipynb` |
| 30 Ekim | **Pilot kararı:** geçti, 7 değişiklikle | `notlar/pilot_karari.md` |
| 30 Ekim | **TBMM ön işleme:** 228 birleşim bulundu, 60 indirildi, kodlama tespiti, temizlik, kalite filtresi, 54 belge | `analiz/tbmm_onisleme.ipynb`, `veri/tbmm_kunye.csv` |

---

## 3. Bulgular (pilot)

Tek samanlık, iğne ortada, kategori başına 10 çift. **Bunlar sinyal, kanıt değil.** Ana deneyde doğrulanacak.

- **Düzenek doğru çalışıyor.** Tam önbellekte 30/30 çift doğru. İğne pencere içindeyken StreamingLLM %100 doğru. İğne silinince model %100 "metinde yok" diyor.
- **A/B sorusunda gizli bir yatkınlık vardı.** Bilgi yokken model hep "ödenmedi" diyordu. Bu yüzden "ödenmedi" cevabının hafızadan mı tahminden mi geldiği ayırt edilemiyordu. Üç seçenekli soru bunu çözdü: iğnesiz çalıştırmalarda 30/30 "metinde yok".
- **Hal ekinde ek kayboluyor, ama bulgu önce şişkin çıktı.** İlk pilot samanlığı (`tbmm-ornek-01`) içindekiler sayfasıyla başlıyordu ve iğne orada göze batıyordu. Aynı 30 çift 30 farklı temiz TBMM belgesinde tekrar edildi (`analiz/temiz_tarama.ipynb`):
  - Soru sıkıştırmadan sonra sorulduğunda SnapKV iğneyi çok daha erken atıyor. 4096'da iğne_tutulan 0,85'ten 0,40'a düştü ve cevapların çoğu "yok".
  - Ek kaybı ("karşı") 8K'da 5120–6144 bütçesinde ortaya çıkıyor. Hal ekindeki karşı cevapların hepsi "-den → -e" yönünde, pilottaki gibi; ama yalnızca 8 satır (5 çift).
  - Soru sıkıştırmadan önce verilince SnapKV 512 bütçede bile tam önbellekle aynı cevabı veriyor (53/60).
- **Olumsuzlukta ek tek başına kaybolmuyor.** Bilgi cümleye yayılıyor. Hedefli silmede yalnızca "-me" parçaları silinince cevap değişmiyor, sonraki token'lar da silinince değişiyor. Kısmi tutulmada birkaç kez ters yönde hata var: "ödendi" yerine "ödenmedi" (olumsuzluk ekleniyor).
- **Kökte bilgi topluca gidiyor** (temiz samanlıkta "karşı" 0). 3 kök çifti tam önbellekte bile "yok" diyor; seçenek kelimeleri samanlıkta geçmiyor, neden açık. K3 kuralıyla elenirler.

- **Token düzeyinde, gerçek metinde (iğnesiz) ön kayıtlı doğrulama.** 54 belgede keşfedilen 5 fark, hiç bakılmamış 48 yeni belgede (27/5 ve 28/4) önceden yazılmış testlerle sınandı; beşi de doğrulandı (`notlar/token_onkayit.md`).
  - ExpectedAttention ve SnapKV "-den" ekli token'ları "-e" ekli token'lardan sırasıyla 8,5 ve 5 puan daha az tutuyor (4096 bütçe, aynı kelime içi konum). Bu, iğne deneyindeki "-den → -e" hatalarının mekanizması.
  - Olumsuzluk eki ExpectedAttention'da 5 puan, SnapKV'de 2 puan daha az tutuluyor. SnapKV etkisi keşfe göre küçüldü.
  - Knorm ekli token'ların hepsini ~10 puan daha az tutuyor.

Şimdilik başlıktaki soruya cevabımız: **"Soruyu bilmeyen sıkıştırma çoğu zaman cümleyi bütünüyle siliyor. Ek, yalnızca iğnenin kısmen tutulduğu dar bir bütçe aralığında tek başına kayboluyor; bu da en çok hal ekinde ve '-den → -e' yönünde."** Ayrıntı: `notlar/pilot_karari.md` bölüm 7.

---

## 4. Yol haritası: 8 hafta

1. hafta 26 Ekim'de başladı. Teslim aralığın son haftası. Plan asıl işi 20 Aralık'ta bitirecek şekilde yapıldı. 21–27 Aralık (H9) ek tampon: geciken işler, bonuslar ya da sunum provası için.

| Hafta | Tarih | Ana iş | Kapı (geçmezse B planı) |
| --- | --- | --- | --- |
| H1 | 26 Eki – 1 Kas | Pilot, devam kararı, TBMM ön işleme | ✅ Geçti |
| **H2** | 2 – 8 Kas | Ana deney altyapısı (`deney/ana.py`), eşdeğerlik testi, çift şablonları | **K2:** hızlı altyapı kvpress ile birebir aynı sonucu veriyor mu? |
| H3 | 9 – 15 Kas | Çift seti tamam, İngilizce set, ana deney ön kaydı, kuru çalışma | **K3:** tam önbellekte çift doğruluğu ≥ %90 mı? |
| H4 | 16 – 22 Kas | Ana deney: Qwen (TR + EN), ardından Llama | **K4:** çekirdek koşular bitti mi? |
| H5 | 23 – 29 Kas | Veri madenciliği (ders listesi 1–16), müdahale testi | |
| H6 | 30 Kas – 6 Ara | Genelleme: ikinci model, bağlam uzunluğu, ikinci alan; bonuslar | |
| H7 | 7 – 13 Ara | Tampon, sağlamlık kontrolleri, etkileşimli demo, rapor taslağı | |
| H8 | 14 – 20 Ara | Rapor, sunum, prova | |
| H9 | 21 – 27 Ara | Ek tampon, son düzeltmeler | Teslim: aralığın son haftası |

**Öncelik katmanları.** Zaman daralırsa yukarıdan aşağıya kesilir, çekirdek hiç kesilmez.

| Katman | İçerik |
| --- | --- |
| **Çekirdek** | Qwen3-8B, Türkçe 3 kategori, SnapKV + StreamingLLM, üç seçenekli soru, madencilik (temel ve dilsel özellik karşılaştırması) |
| **Güçlü** | İngilizce karşılaştırma, ExpectedAttention ve Knorm, 3 konum, Llama-3.1-8B, kelime-duyarlı sıkıştırma müdahalesi |
| **Bonus** | 4K/16K bağlam, ikinci alan (Resmî Gazete), KV nicemleme, kümeleme ve birliktelik kuralları, etkileşimli demo |

---

## 5. Haftalık ayrıntı

İşin büyük kısmı Emre'de (deney, madencilik, rapor). Ekip arkadaşı GPU gerektirmeyen destek işlerini alır: şablonların doğallık kontrolü, İngilizce veri, rapor bölümleri. Laboratuvar bilgisayarı (GPU) gerektiren işler ⚡ ile işaretli.

### H2 (2 – 8 Kasım): altyapı ve şablonlar

- [x] ⚡ Pilot bulgularının temiz TBMM samanlıklarıyla tekrarı (`analiz/uc_secenek_temiz.ipynb`, `analiz/temiz_tarama.ipynb`): sonuç `pilot_karari.md` bölüm 7 (D8–D11)
- [x] ⚡ **Zorla morfem bölme kapı testi** (`analiz/bolme_kapi.ipynb`, `bolme_kapi2.ipynb`): ek kendi token'ı olunca tam önbellekte doğruluk korunuyor mu? Sonuç: K3'ün eleyeceği 3 kök çifti dışında morfem 52/54 (%96), normal 54/54; kapı geçti. Model morfem bölmeyi "minimal"den doğal buluyor. Öneri: yardımcı koşul (`ana.py --bolmeler normal,morfem`, yalnız hal eki), çift başına tam önbellek süzgeciyle ([araştırma notu](notlar/arastirma_iyilestirme.md) bölüm 1)
- [x] ⚡ **Token düzeyi tutulma kaydı** (`analiz/token_kayit.ipynb`): 54 belge, iğnesiz, SnapKV/Knorm/ExpectedAttention. Ana madencilik setinin hamı (araştırma notu bölüm 3)
- [x] Token setine biçimbilim özellikleri (`deney/ozellik.py`, zeyrek): ek türü, sözcük türü, kök/ek token'ı. Ön kayıtlı doğrulama: [token_onkayit.md](notlar/token_onkayit.md)
- [ ] 3 kök çiftinin tam önbellekte "yok" demesinin nedeni (iğnenin çevresine bak)
- [x] `deney/ana.py`: tek ön dolum (prefill), çok bütçe, çok yöntem (bkz. [Bölüm 8](#8-zaman-ve-bellek-tasarrufu)). kvpress 0.5.5 kaynak kodu okundu, varsayım doğru ([karar notu](notlar/ana_altyapi.md) bölüm 1)
  - [x] Soru sıraları: 4 değil **6 sıra** (üç seçeneğin bütün sıraları). 4 sırada harf yatkınlığı yapay "yok" cevabı üretiyor (karar notu bölüm 2, A1)
  - [x] `fark_sonrasi_tutulan`, ayrıca `kelime_`, `ek_`, `sonrasi_`, `fark_tam_tutulan` ve katman başına `fark_katman`
  - [x] İğnenin log olasılığı (`log_p_igne`, `log_p_kelime`), seçenek kelimelerinin samanlıkta geçme sayısı, isteğe bağlı serbest cevap (`--serbest`)
- [ ] Boyutu eşleşmiş rastgele kontrol (hedefli silmede, D4)
- [x] ⚡ **Eşdeğerlik testi (K2)** (`analiz/k2_esdegerlik.ipynb`): 20 bağlam × 4 yöntem × 3 bütçe = 240 koşulun 240'ı bit düzeyinde aynı, olasılık farkı 0. Soru önce kipi de aynı. Hızlanma 3,3 kat (bağlam başına 4,9 sn'ye 16,5 sn)
- [x] ⚡ **Soru sırası kontrolü** (`analiz/soru_sirasi.ipynb`): yatkınlık doğrulandı, sonuç karar notu bölüm 9.
- [x] ⚡ **Soru biçimi testi** (`analiz/soru_bicimi.ipynb`): tam cümle seçenekler kazandı, varsayılan oldu (A5). Bağlam başına 4,1 sn
- Önceki not: kuru çalışmada "karşı" cevapların çoğu soruda önce anılan seçenekti (Knorm 38/43, kökte bile 11/12; hal ekinde SnapKV + ExpectedAttention 7/7). `ana.py --soru-sirasi 2` (varsayılan) soru metnini iki sırayla sorar: 2 × 6 = 12 soru (A4)
- [x] Her sonuç satırına kvpress / transformers / torch sürümü, dikkat arka ucu (sdpa / eager) ve git commit kimliği yazılır (A2, A3)
- [x] ⚡ 5 elle kontrol (pilot E1'de eksik kalmıştı): K2 notebook'unun 3. bölümü. Ortalama tutulma bütçe oranına eşit, SnapKV penceresi ve ExpectedAttention'ın ilk 4 token'ı tam tutuluyor; token tabloları doğru
- [ ] Şablon yazımı: kategori başına 25–30 şablon. **Taslağı Claude üretir**, Emre ve ekip arkadaşı her çifti doğallık ve "tek fark" açısından kontrol eder (en büyük riski, R1, böyle küçültürüz)
  - [x] Taslak: `veri/sablon_taslak.jsonl`, 67 şablon → `deney/cift_uret.py` → 201 çift. Ekleri kod üretiyor, zeyrek 201/201 doğruladı (karar notu bölüm 6)
  - [x] Ek çiftleri: -e/-den (54), -de/-den (18), -e/-de (18); olumsuzlukta 5 zaman + "değil" (87); -li/-siz (24, isteğe bağlı). -i/-e çıkarıldı: aynı fiille iki hâlin de doğal olduğu çift yok
  - [x] -e/-den'de fiilin olağan yönü dengeli: 6 hedef (gönderildi...), 6 kaynak (alındı...), 6 nötr (taşındı...)
  - [x] Ses değişkenleri: -a/-e/-ya/-ye, -da/-de/-ta/-te, -dan/-den/-tan/-ten'in hepsi var
  - [ ] **Gözden geçirme:** `veri/sablon_kontrol.csv`, `dogal_mi` sütunu (Emre + ekip arkadaşı)
  - [ ] Kök kategorisi (ekip arkadaşının planında)
- [ ] Biçimbilim özellik çıkarıcı (`deney/ozellik.py`): ek türü, ses değişkeni, ekin token'a ayrı düşüp düşmediği, kelime sıklığı (TBMM derleminden), fiilin olağan tamlayıcısı
- [ ] İngilizce samanlık: TheyWorkForYou (Birleşik Krallık parlamentosu) indirme ve ön işleme, aynı notebook yapısıyla

### H3 (9 – 15 Kasım): veri seti ve ön kayıt

- [ ] **TBMM yerinde oylama sonuçları seti:** "...önergesi kabul edilmiştir / edilmemiştir" cümleleri, metne ekleme yapmadan soru (araştırma notu bölüm 2)
- [ ] TurBLiMP fiil listesi: hangi fiil hangi hali alır; hal eki şablonlarında fiil–hal karışıklığını ayırmak için
- [x] Çiftler şablonlardan üretilir, şablonlar **önce** eğitim / geliştirme / test olarak ayrılır (sızıntı önlemi): `cift_uret.py`, grup içinde ~%60/20/20
- [ ] ⚡ Tam önbellek ve iğnesiz eleme koşusu (K3): tam önbellekte yanlış ya da iğnesiz tahmin edilebilen çiftler kurala göre çıkar
- [ ] İngilizce çiftler: olumsuzluk (paid / not paid) ve yön (to / from the depot). Türkçedeki hal eki karşılaştırmasının doğrudan karşılığı
- [ ] **Ana deney ön kaydı** ([`notlar/ana_deney_kayit.md`](notlar/ana_deney_kayit.md), **taslak hazır**): birincil ölçü `ayrim`, H-A1–H-A4, K3 eleme, madencilik setleri. Şablonlar bitince Emre'nin onayıyla kilitlenir
- [x] ⚡ Kuru çalışma: 20 bağlam tam ızgara (K2 notebook'unun 4. bölümü). Bağlam başına 7,7 sn (8 token serbest cevap dahil). Harf olasılığı ile serbest cevap uyumu %100 (380 satır). Knorm satırlarının %42'sinde en yüksek olasılık 0,5'in altında: model bilgiyi kaybedince "yok" demiyor, harfe göre cevap veriyor
- [ ] **Samanlık kontrolü:** seçenek kelimeleri (ör. "şantiye", "Bursa") samanlıkta geçiyorsa o çift başka belgeye konur; geçme sayısı özellik olarak kaydedilir. Kod hazır: `cift_uret.py --belge-ata` (Korkut'ta), `ana.py` sayıları her satıra yazıyor. Belgeler de bölünür: test çiftleri doğrulama belgelerine (27/5, 28/4) gider
- [ ] **Rapor iskeleti:** giriş, literatür ve yöntem bölümleri şimdiden yazılmaya başlar (deney koşarken). Rapordaki şekillerin listesi dondurulur (Bölüm 7)

### H4 (16 – 22 Kasım): ana deney

- [ ] ⚡ Qwen3-8B, Türkçe + İngilizce tam ızgara (gece koşusu, `tmux` içinde, kaldığı yerden devam eder)
- [ ] ⚡ Llama-3.1-8B-Instruct: önce tam önbellek kontrolü, sonra aynı ızgara
- [ ] ⚡ **Serbest cevap doğrulaması:** ızgaranın ~%10'unda model cevabı serbestçe yazar. Zorunlu seçimle (A/B/C) uyumu ölçülür. Ölçümümüzün yapay olmadığını gösterir
- [ ] Her sabah sonuçlar push edilir (Korkut'a bir şey olursa veri kaybolmasın)
- [ ] Sonuç tablosu dondurulur (`sonuclar/ana_*.csv`) ve ilk betimsel grafikler hazırlanır

### H5 (23 – 29 Kasım): madencilik ve müdahale

- [x] `analiz/madencilik.ipynb` (kod `analiz/madencilik.py`, tablolar `sonuclar/madencilik/`): token kaydı (keşif 54 + doğrulama 48 belge) üzerinde sınıflandırma, Apriori, aykırı değer; test çiftlerinde kümeleme ve hata sınıflandırması; ders listesinin 16 adımı. İlk deneme `analiz/arsiv/`
- [ ] Token düzeyi model: konum ve sıklık sabitken ek taşıyan token'lar daha çok mu atılıyor? Lojistik regresyon + gradyan artırma, belge bazında gruplu CV, SHAP, Apriori
- [ ] Çift düzeyi **kırılma bütçesi** (cevabın ilk bozulduğu bütçe) hedefi ve hata profillerine göre kümeleme
- [ ] ⚡ **KV takası** (yalnız hal eki, morfem bölmeyle): yalnız ek token'ı / ek + sonrası takas → doğrudan ve toplam etki
- [ ] ⚡ Müdahale: **kelime-duyarlı sıkıştırma** (bir kelimenin bir token'ı tutuluyorsa diğerleri de tutulur) ile SnapKV ve ChunkKV'nin aynı bütçede karşılaştırması

### H6 (30 Kasım – 6 Aralık): genelleme ve bonuslar

- [ ] ⚡ Bağlam uzunluğu: 4K ve 16K (önce bellek testi)
- [ ] ⚡ İkinci alan: Resmî Gazete samanlığı (öneride vardı)
- [ ] ⚡ **Doğal iğne:** 50 çift, TBMM'den alınmış gerçek cümlelerle ("... Komisyona gönderilmiştir" / "Komisyondan ..."). Yapay iğneyle aynı sonucu veriyor mu? Yapay cümlenin metinde "sırıtması" sonucu etkiliyor mu?
- [ ] Alternatif dil karşılaştırması (küçük): aynı TBMM samanlığının İngilizce çevirisi. İçerik sabit kalır, yalnız dil değişir
- [ ] ⚡ **Belebele (Türkçe, 900 soru):** pasaj başka pasajların arasına gömülür; cevabı eke bağlı sorular ayrı raporlanır (dış geçerlilik)
- [ ] ⚡ Bonus: **ek koruma** (ek token'larını korumaya alan basit kural); hata düşüyor mu?
- [ ] ⚡ Bonus: KV nicemleme (4 bit). Silme yerine "gürültü" ekin üzerinde aynı etkiyi yapıyor mu?

### H7 – H8 (7 – 20 Aralık): kapanış

- [ ] Sağlamlık: farklı tohum (seed), farklı samanlık örneklemi, bootstrap güven aralıkları
- [ ] Etkileşimli demo: bir cümle seç, bütçeyi kaydır, hangi token'ların tutulduğunu renkli gör
- [x] `analiz/rapor.ipynb` (kod `analiz/rapor.py`): rapordaki 10 şeklin sayıları ve T1–T7 tabloları `sonuclar/rapor/`'a (grafik çizmez; çizimler Emre ve Mert'te, sütunlar `sonuclar/rapor/BENIOKU.md`'de). Ayrıca bütün analiz betiklerini yeniden çalıştırıp kayıtlı çıktılarla karşılaştırır (8 Kasım: hepsi aynı)
- [ ] Rapor (yöntem, bulgular, sınırlılıklar, sonradan yapılan değişiklikler) ve sunum

---

## 6. Ana deney tasarımı

| Boyut | Değerler | Not |
| --- | --- | --- |
| Model | Qwen3-8B (çekirdek), Llama-3.1-8B-Instruct (güçlü) | |
| Dil | Türkçe 3 kategori × ~100 çift; İngilizce 2 kategori × ~100 çift | Öneriyle aynı ölçek |
| Konum | baş / orta / son | Pilotta yalnız orta vardı |
| Bağlam | 8K (çekirdek), 4K ve 16K (bonus) | |
| Yöntem | SnapKV, ExpectedAttention, Knorm, StreamingLLM (yalnız son konum) | Dikkat tabanlı, soru-bağımsız tasarlanmış, dikkatsiz, konumsal: dört farklı aile |
| Bütçe | 8K'da 7168, 6144, 5120, 4096, 3072, 2048 (oran 0,90–0,25) | Temiz samanlıkta ayırt edici aralık 6144–4096 (pilot_karari D8) |
| Soru yeri | Ana: soru sıkıştırmadan sonra. Kontrol: soru önce, 512, 256, 128 | Soru önce verilince 512'de bile hata yok (D9) |
| Soru | "Metne göre hangisi doğru?" + iğnenin iki sürümü tam cümle + "yok", 6 harf sırası | Soru seçenekleri anmadığı için önce anılan seçenek yatkınlığı yok; harf yatkınlığı 6 sırayla gider (A1, A5). Kelime biçimi (12 soru, A4) yardımcı |
| Kontrol | Çift başına iğnesiz; pozitif kontrol (son konum) | |

**Ön kayda girecek hipotezler (taslak):**

- **H-1:** Aynı bütçede SnapKV ile "karşı" oranı hal ekinde olumsuzluktan yüksektir.
- **H-2:** `fark_tutulan` düştükçe "karşı" ve "yok" oranları artar. "Karşı" en çok iğnenin kısmen tutulduğu bölgede görülür.
- **H-3:** Biçimbilimsel özellikler, genel özelliklere eklendiğinde hata tahmininde PR-AUC'yi artırır (şablon bazında çapraz doğrulama, bootstrap güven aralığı).
- **H-4:** Kelime-duyarlı sıkıştırma, aynı bütçede hal ekindeki "karşı" oranını SnapKV'ye göre düşürür.
- **H-5 (dil karşılaştırması):** İngilizcede "to / from" ayrımı, Türkçedeki "-e / -den" ayrımından daha az "karşı" hatası üretir. Ayrı bir kelime, bir ekten daha zor kaybolur.

**Raporlama kuralları:** bütçe hem mutlak (token) hem oran olarak verilir (4K/16K karşılaştırması için). 5 hipotez için Holm düzeltmesi uygulanır, p değerinin yanında etki büyüklüğü de verilir.

**Tahmini süre** (pilotta bir çalıştırma ~1,13 sn ve sürenin neredeyse tamamı ön dolum):

| | Bağlam sayısı | Koşul / bağlam | Klasik yol | Hızlı yol (Bölüm 8) |
| --- | --- | --- | --- | --- |
| Qwen, Türkçe | 600 öğe × 3 konum = 1.800 | ~25 | ~14 saat | ~3 saat (cümle biçimi, 6 soru; Knorm dahil tahmin) |
| Qwen, İngilizce | 400 × 3 = 1.200 | ~25 | ~9 saat | ~2 saat |
| Llama, ikisi | 3.000 | ~25 | ~23 saat | ~5 saat |

Hızlı yol K2'de ölçüldü: 3,3 kat. Süre artık çoğunlukla soru adımında (koşul × 12 soru), ön doldurmada değil.

---

## 7. Veri madenciliği planı

**Veri birimi.** Sonuç tablosunda her satır bir çalıştırma (öğe × yöntem × bütçe × konum). Hedef değişken: cevap türü (doğru / karşı / yok). İki ikili görev: "hata mı?" ve "karşı mı?" (ek kaybı).

**Özellikler:**

| Grup | Özellikler |
| --- | --- |
| Genel (temel model) | yöntem, bütçe oranı, konum, bağlam uzunluğu, `igne_tutulan`, `fark_tutulan`, `fark_sonrasi_tutulan`, iğne token sayısı, iğnesiz yatkınlık |
| Biçimbilimsel (dilsel model) | kategori, ek türü (-e/-den/-de/-i/-me), ses değişkeni (-da/-ta, -ya), `ek_ayri`, `govde_ayni`, `parca_farki`, kelime sıklığı, fiilin olağan tamlayıcısı, ek uzunluğu |

**İki ayrı soru, iki ayrı model.** Tutulma oranları (`igne_tutulan`, `fark_tutulan`) ancak sıkıştırmadan sonra ölçülebiliyor. Bu yüzden:

- **Tahmin modeli** yalnız önceden bilinen özellikleri kullanır (yöntem, bütçe, konum, kategori, biçim özellikleri). "Bu çift, bu ayarda bozulur mu?" sorusunu cevaplar. H-3 bu modelle test edilir.
- **Mekanizma modeli** tutulma oranlarını da kullanır. "Bozulduğunda ne oluyor?" sorusunu açıklar.

**Kategori etkisini ayırmak için ablation.** Dilsel özelliklerin katkısı sadece "kategori"den mi geliyor? Üç set karşılaştırılır: genel; genel + kategori; genel + kategori + ince biçim özellikleri (ek türü, ses değişkeni, token bölünmesi).

**Sızıntı önlemi.** Çapraz doğrulamada gruplar hem şablona hem samanlık belgesine göre ayrılır.

**Ders listesinin 16 adımı nerede uygulanıyor:**

| Adım | Nerede |
| --- | --- |
| 1–6, 8, 10–12: sütunlar, read_csv, head/tail, shape, info, unique, describe, duplicated, isnull, aykırı değer | TBMM künyesi (`analiz/tbmm_onisleme.ipynb`, yapıldı) ve ana sonuç tablosu |
| 7, 9: fillna / dropna | Ana tablo: `kritik_tutulan` olumlu sürümde tanımsız (boş). Silinmez, "tanımsız" bayrağıyla doldurulur |
| 13: encoding (kategorik → sayısal) | yöntem, kategori, ek türü, konum → one-hot. Sıralı olanlar (bütçe) → sayısal |
| 14: normalizasyon | Bütçe oranı (bütçe / bağlam), tutulma oranları zaten 0–1, kelime sıklığı → log |
| 15: doğruluk ölçüleri | Confusion matrix, accuracy, F1 ve **PR-AUC** ("karşı" az görüldüğü için asıl ölçü bu) |
| 16: hiperparametre optimizasyonu | Şablon bazında GroupKFold içinde grid search; iç içe çapraz doğrulama |

**Dört madencilik görevinin dördü de var** (`analiz/madencilik.ipynb`):

1. **Sınıflandırma:** "bu token atılır mı?" Token kaydında (816 000 token) konum / +yüzey / +biçimbilim özellik setleri, lojistik regresyon ve gradyan artırmalı ağaç; belgeye göre gruplu ve iç içe doğrulama, doğrulama belgelerinde tek ölçüm. Ayrıca ana deneyin çiftlerinde "yanlış / karşı" sınıflandırması (genel ve dilsel özellik setleri, H-3).
2. **Kümeleme:** test çiftlerinin bozulma profili (bütçe azaldıkça olasılığın karşı seçeneğe mi "metinde yok"a mı kaydığı) k-means ve Ward ile; kümeler dilbilgisi kategorisiyle ARI ve Fisher testiyle karşılaştırılır.
3. **Birliktelik kuralları (Apriori):** ör. `{hal=ayrılma, kelime_ici, konum=orta} → ATILDI`; keşif belgelerinde bulunur, doğrulama belgelerinde yeniden ölçülür.
4. **Aykırı değer:** belge profillerinde Isolation Forest ve IQR; tam önbellekte bile yanlış cevaplanan bağlamlar.

**İstatistik:** ana hipotezler için öğe ve şablon rastgele etkili lojistik regresyon. v1 ile v2 karşılaştırmasında McNemar testi. Bütün oranlar bootstrap güven aralığıyla verilir.

**Rapordaki şekiller (analiz kodu bunlara göre yazılır):**

1. Bütçe azaldıkça cevap türlerinin payı (doğru / karşı / yok), kategori başına
2. "Karşı" oranı ile `igne_tutulan` ilişkisi (kısmi tutulmada tepe beklentisi)
3. PR eğrileri: genel ve dilsel özellik setleri
4. Token haritası: bir iğnenin hangi token'larının hangi bütçede tutulduğu
5. Türkçe "-e / -den" ile İngilizce "to / from" karşılaştırması
6. Müdahale: SnapKV, ChunkKV ve kelime-duyarlı sıkıştırma, aynı bütçede

---

## 8. Zaman ve bellek tasarrufu

1. **Tek ön dolum, çok bütçe (K2'de ölçülen kazanç 3,3 kat).** Pilotta her bütçe için metnin tamamı baştan okunuyordu. SnapKV gibi yöntemler her token'a bir puan verir ve en yüksek puanlıları tutar. Bu puanlar bütçeden bağımsızdır. Yani metin **bir kez** okunur, puanlar kaydedilir, sonra her bütçe için ilk k token seçilir. Aynı ön dolumda birden fazla yöntemin puanı da kaydedilebilir.
2. **Tam önbellekten seçme.** Her koşul için tam önbellekten o koşulun token'ları seçilir (`gather`), soru sorulur, sonra tam önbelleğe dönülür. İlk plandaki "büyükten küçüğe aynı önbelleği budama" yapılmadı: SnapKV puanları bf16 ve eşitlik çok, küçük bütçenin seçtikleri büyük bütçeninkilerin alt kümesi olmayabiliyor.
3. **Soru sıraları.** 12 soru (2 kelime sırası × 6 harf sırası) aynı önbellek üzerinde arka arkaya sorulur; her sorudan sonra önbellek eski uzunluğuna kırpılır. Toplu (batch) sorma süre gerekirse eklenir.
4. **Kaldığı yerden devam.** Her satır anında diske yazılır. Kesinti olursa aynı komut kaldığı yerden sürer (pilotta da vardı).
5. **Öncelik sırası.** Gece koşuları çekirdekten bonusa doğru sıralanır. Sabah hangi katmanın bittiği bellidir.
6. **v1 ve v2 ortak öneki (isteğe bağlı).** İğneden önceki metin iki sürümde aynı. Bu kısmın önbelleği paylaşılabilir. Karmaşık olduğu için ancak süre yetmezse yapılır.

**Doğrulandı (K2):** 1. ve 2. madde kvpress'in her katmanı ön dolum sırasında nasıl budadığına dair bir varsayıma dayanıyordu. 20 bağlamda doğrudan kvpress ile karşılaştırıldı: 240/240 koşul bit düzeyinde aynı.

---

## 9. Riskler, tedbirler ve B planları

| # | Risk | Olasılık | Tedbir | B planı |
| --- | --- | --- | --- | --- |
| R1 | Şablon yazımı yetişmez (~300 çift el emeği) | Yüksek | İş bölümü, şablon + yuva (yer adı × fiil) ile yarı otomatik üretim | Kategori başına 60 çift; TBMM'den gerçek cümle madenciliğiyle iğne üretimi |
| R2 | Hızlı altyapı kvpress ile aynı sonucu vermez | Orta | K2 eşdeğerlik testi | Klasik döngü + daha az koşul (SnapKV + StreamingLLM, 4 bütçe), iki gece |
| R3 | "Karşı" hatası çok az çıkar (sınıf dengesizliği) | Orta | Hal eki çiftlerini artırmak, PR-AUC, sınıf ağırlıkları | İkili "hata" hedefi + "karşı" için betimsel ve nedensel analiz (hedefli silme) |
| R4 | Harf, konum ve soru metni sırası yatkınlığı | Ortaya çıktı (K2 kuru çalışma: önce anılan seçenek) | 6 harf sırası × 2 kelime sırası | Kalıp başına sonuç `p_soru_sira`'da, sıra bazında ayrı raporlama |
| R5 | Korkut meşgul ya da erişilemez | Orta | Gece koşuları, öncelik katmanları | Yalnız çekirdek katman (~2 saat GPU) |
| R6 | Llama Türkçede tam önbellekte zayıf | Orta | Önce tam önbellek kontrolü | Llama yalnız İngilizce karşılaştırmada; Türkçe için başka model (ör. Gemma) |
| R7 | Hal hatalarının yönü ekten değil fiilden geliyor | Orta | Fiil dengesi, "olağan tamlayıcı" özelliği | Bu da bir bulgu: "ek kaybolunca model fiile göre tahmin ediyor" |
| R8 | Ekip arkadaşının kurulumu gecikir | Yüksek | GPU gerektirmeyen işler (şablon, İngilizce veri, rapor) | Emre + Claude çekirdeği taşır |
| R9 | Sonradan değişiklik sayısı artar, güvenilirlik sorgulanır | Orta | Ana deney ön kaydı, değişiklik günlüğü | Sonradan analizleri raporda ayrı bölümde, "keşif" olarak sunmak |
| R10 | Tek tokenizer'a özgü sonuç | Orta | İkinci model (farklı tokenizer) | Tokenizer bölünmesini özellik olarak modele koymak |
| R11 | Kaynakların kullanım koşulları | Düşük | Metinler yerine indirme betikleri paylaşılır | |
| R12 | Samanlıkta seçenek kelimeleri geçiyor, model cevabı oradan alıyor | Orta | Samanlık kontrolü (H3), geçme sayısı özellik | Etkilenen çiftler ayrı raporlanır |
| R13 | Zorunlu seçim (A/B/C) gerçek kullanımı yansıtmıyor | Orta | Serbest cevap doğrulaması (%10) | Uyum düşükse bulgular "zorunlu seçim altında" diye sınırlandırılır |
| R14 | Yapay iğne metinde sırıttığı için sıkıştırma onu farklı davranıyor | Orta | Doğal iğne denemesi (H6) | Sınırlılık olarak raporlanır |
| R15 | Dilsel özelliklerin etkisi aslında kategori farkı | Orta | Ablation (Bölüm 7) | "Kategori düzeyinde fark var, ince biçim katkısı yok" da raporlanabilir bir sonuç |
| R16 | Rapor sona sıkışır | Orta | Rapor iskeleti H3'te başlar | H9 tamponu |

---

## 10. Projeyi öne çıkaracak noktalar

1. **Ön kayıt ve dürüst değişiklik günlüğü.** Eşikler deneyden önce yazıldı, sapmalar gerekçesiyle kayıtlı. Ders projelerinde nadir görülür, bilimsel olgunluk gösterir.
2. **Korelasyon değil nedensellik.** Hedefli silme, bilginin hangi token'larda durduğunu doğrudan test ediyor. Kısmen erkenden yapıldı.
3. **Sadece sorunu bulmak değil, çözüm de denemek.** Kelime-duyarlı sıkıştırma: bulgudan (kök kalıyor, ek gidiyor) doğrudan türeyen, ucuz bir düzeltme. kvpress'teki ChunkKV'den farkı: parçaları sabit uzunlukta değil kelime sınırında birleştirmesi.
4. **İki katmanlı ön işleme.** Metin tarafında kodlama tespiti, temizlik, kalite filtresi; tablo tarafında dersin 16 adımı. İkisi de notebook'ta adım adım görülebiliyor.
5. **Dört madencilik görevinin dördü de.** Sınıflandırma, kümeleme, birliktelik kuralları, aykırı değer. Dersin kapsadığı her yöntemin gerçek bir veri üzerinde anlamlı bir soruya uygulanması.
6. **Verimlilik katkısı.** "Tek ön dolum, çok bütçe" kvpress ile bit düzeyinde aynı sonucu 3,3 kat hızla veriyor (K2). Ölçülmüş hız tablosu raporda ayrı bir katkı olur.
7. **Dil karşılaştırması.** Türkçe "-e / -den" ile İngilizce "to / from" aynı anlam farkı. Ek mi, ayrı kelime mi? Biçimbilimsel tipolojiye doğrudan bağlanan bir soru.
8. **Etkileşimli demo.** Sunumda bir cümle ve bütçe seçilir, tutulan token'lar renkli gösterilir. Bulgu tek bakışta anlaşılır.
9. **Tam tekrar üretilebilirlik.** Repo, notebook'lar, sabit tohumlar, künye tablosu, indirme adresleri. Herkes aynı sonucu yeniden üretebilir.

---

## 11. Açık sorular

- Sunum biçimi (süre, rapor uzunluğu) ne olacak? (Teslim: aralığın son haftası.)
- Ekip arkadaşının işleri GPU gerektirmiyor (şablon, İngilizce veri, madencilik, rapor). GPU işleri Korkut'ta Emre'de kalıyor.
- İngilizcede ikinci kategori: yön (to / from) önerildi, onay bekliyor.
- Hocaya ara rapor gerekiyor mu?

---

## 12. Klasörler, kurulum, çalışma düzeni

| Klasör | İçerik |
| --- | --- |
| `deney/` | Deney kodu: **`ana.py` (ana deney: tek ön doldurma, çok yöntem × bütçe, 6 soru sırası)**, `cift_uret.py` (şablondan çift üretimi, zeyrek denetimi, belge ataması), `dongu.py` (A/B pilot döngüsü), `uc_secenek.py` (üç seçenekli soru), `bolme.py` (zorla morfem bölme), `token_kayit.py` / `ozellik.py` / `token_dogrulama.py` (token düzeyi tutulma, biçimbilim, ön kayıtlı testler), `hedefli_sil.py` (token'ları elle silme), `tbmm_indir.py` (tutanak temizleme), `token_ek.py`, `model_ayir.py`, `smoke.py` |
| `analiz/` | Notebook'lar: TBMM ön işleme, pilot, hedefli silme, üç seçenek denemeleri, deney koşuları, `madencilik.ipynb`, `rapor.ipynb` (rapor sayıları, yeniden üretim kontrolü). Analiz betikleri (`*_analiz.py`) |
| `veri/` | Çift dosyaları (`*.jsonl`), TBMM künyesi ve adres listesi. `veri/ham/` ve `veri/html/` GitHub'da yok, notebook ile yeniden üretilir |
| `sonuclar/` | Deney çıktıları (CSV) ve analiz çıktıları (`*_cikti.txt`). `sonuclar/madencilik/`: madencilik tabloları. `sonuclar/rapor/`: rapordaki şekillerin sayıları ve tablolar |
| `notlar/` | Ön kayıtlar (`kararlar.md`, `kararlar_ek.md`, `token_onkayit.md`), `pilot_karari.md`, `arastirma_iyilestirme.md`, `ana_altyapi.md` (ana deney kararları ve kaynakları) |

**Kurulum**

```bash
python -m venv ~/venvs/kvp && source ~/venvs/kvp/bin/activate
pip install -r requirements.txt
pip install notebook ipykernel matplotlib && python -m ipykernel install --user --name kvp
```

RTX 4090 (24 GB) üzerinde çalışıyor. Qwen3-8B, 8K bağlamda en çok ~18,4 GB kullanıyor.

**Çalışma düzeni**

- İki bilgisayar (Korkut ve kişisel bilgisayar) arasındaki tek ortak nokta GitHub.
- Başlarken `git pull`, bitirirken terminalden `git add -A && git commit -m "..."; git pull --no-rebase --no-edit; git push`.
- Kısa koşular ve analizler `analiz/` altındaki notebook'larda, 30 dakikadan uzun koşular `tmux` içinde betikle.
- Jupyter şu komutla açılır (SSH şifresi bir kez sorulur):
  `source ~/venvs/kvp/bin/activate && eval "$(ssh-agent -s)" && ssh-add ~/emre/.ssh/sikistirma_key && python -m notebook`

---

## Plan gözden geçirmesi (30 Ekim)

İlk planın eleştirel okumasından sonra eklenenler: kök kategorisinin kontrol olarak tanımlanması; samanlıkta seçenek kelimesi kontrolü (R12); serbest cevap doğrulaması (R13); doğal iğne denemesi (R14); tahmin ve mekanizma modellerinin ayrılması; kategori ablation'ı (R15); şablon ve belge bazında gruplu çapraz doğrulama; Holm düzeltmesi ve etki büyüklüğü; mutlak ve oransal bütçe; her yöntem için ayrı eşdeğerlik testi; sürüm kaydı; rapor iskeletinin H3'e çekilmesi (R16); rapor şekil listesi; şablon taslaklarının Claude tarafından üretilmesi; iş bölümünün güncellenmesi; aynı metnin çevirisiyle alternatif dil karşılaştırması.

---

## 13. Kaynaklar

- Ana deney tasarım kararlarının kaynakları (seçenek sırası yanlılığı, ilk token / yazılan cevap, "hiçbiri" seçeneği, soru görünürlüğü, yöntemler): [notlar/ana_altyapi.md](notlar/ana_altyapi.md#kaynaklar)
- kvpress (NVIDIA): https://github.com/NVIDIA/kvpress
- KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction (NeurIPS 2025): https://arxiv.org/abs/2505.23416
- ChunkKV: Semantic-Preserving KV Cache Compression: https://arxiv.org/abs/2502.00299
- TBMM Genel Kurul tutanakları: https://www.tbmm.gov.tr/Tutanaklar/TutanakMetinleri
- Literatür taramasının tamamı (44 çalışma) proje dokümanlarında.
