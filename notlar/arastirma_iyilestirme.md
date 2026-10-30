# Üç zayıf nokta için araştırma

Tarih: 30 Ekim 2026. Konu: (1) eki doğrudan ölçmek, (2) hakemin "yapay" demeyeceği veri, (3) veri madenciliği kısmını sağlamlaştırmak.

## 0. Önce: temiz samanlık sonucu

`sonuclar/uc_secenek_temiz.csv`: aynı 30 çift, her biri farklı bir temiz TBMM belgesinde (soru sıkıştırmadan sonra).

| SnapKV bütçe | iğne_tutulan (eski samanlık) | iğne_tutulan (temiz) | doğru (temiz, 60 satır) |
| --- | --- | --- | --- |
| 4096 | 0,85 | 0,40 | 19 |
| 2048 | 0,67 | 0,11 | 2 |
| 1024 ve altı | 0,45 ve altı | 0,03 ve altı | 0 |

- Hal ekinde karşı seçenek 16'dan **1'e** düştü. Pilotun ana bulgusu temiz metinde tekrarlanmadı. İçindekiler sayfasıyla başlayan eski samanlıkta iğne göze batıyordu, bu yüzden SnapKV onu daha çok tutuyordu.
- Tam önbellekte 60 satırın 54'ü doğru. Hataların hepsi 3 kök çiftinde ve cevap "yok". Olası neden: seçenek kelimeleri ya da konu sözcüğü ("Toplantı") meclis metninde zaten geçiyor.
- Sonuç: 8K'da soru sonradan sorulursa SnapKV iğneyi bütünüyle atıyor. Ekin tek başına kaybolduğu "kısmi tutulma" aralığı ya 4096'nın üstünde ya da bu kurulumda hiç yok.
- Takip: `analiz/temiz_tarama.ipynb` üç şeye bakıyor:
  1. Seçenek kelimesi kontrolü.
  2. Yüksek bütçe (7168, 6144, 5120).
  3. Soru önce (`--soru-once`): SnapKV makalesindeki kurulum; gözlem penceresi soruyu görür.

Bu sonuç aşağıdaki önerilerin sırasını değiştiriyor. Her şeyi iğneye bağlamak yerine **gerçek metin üzerinde token düzeyi analiz** projenin ana direği olmalı (Bölüm 3).

## 1. Eki doğrudan ölçmek

Sorun: Qwen ekleri ayrı token yapmıyor (`fab|rik|aya`, `sat|ılm|ad|ı`). "Ek tutuldu mu" sorusunun cevabı bir token'a denk gelmiyor.

| Seçenek | Ne yapar | Artı | Eksi | Karar |
| --- | --- | --- | --- | --- |
| **A. Zorla bölme** | İğneyi morfemlerine ayırıp token'ları elle veririz: `fabrika` + `dan`. Ek kendi token'ı olur. | Ek doğrudan ölçülür, tek başına silinebilir. Yeni bir araştırma sorusu açar: "Morfem uyumlu bölme eki sıkıştırmaya karşı korur mu?" | Model alışık olmadığı bir girdi görür. | **Öneri.** Önce kapı testi. |
| **B. KV takası** | v1 önbelleğindeki ek token'ının yerine v2'ninkini koyarız. Cevap değişirse bilgi o token'dadır. | Nedensel, temiz. Hedefli silmenin bir adım ötesi. | İki sürümde token sayısı aynı olmalı. Hal ekinde A ile mümkün (`dan` ↔ `ya`). Olumsuzlukta mümkün değil (`me` araya giriyor). | **Öneri, yalnızca hal eki için.** |
| C. Doğrusal yoklama (probing) | Gizli durumlardan hal/olumsuzluk bilgisini okuyan sınıflandırıcı | Literatürde yaygın | Sıkıştırmanın etkisini değil temsili ölçer. Fazladan iş. | Hayır |
| D. Türkçe tokenizer'lı ikinci model | Ekleri ayrı bölen bir model | Doğal bölme | kvpress uyumlu, 8B, talimat ayarlı ve sağlam bir seçenek doğrulanmadı | Şimdilik hayır |

**A'nın dayanağı.** [Broken Tokens? (NeurIPS 2025)](https://arxiv.org/abs/2506.19004):
- Alışılmadık bölmede Qwen2.5-7B-Instruct başarısının %93'ünü koruyor (rastgele bölme). Karakter düzeyinde bölmede bu oran %91.
- Sağlamlığı sağlayan şey talimat eğitimi ve sohbet şablonu. Biz ikisini de kullanıyoruz.
- Bölme ne kadar inceyse kayıp o kadar büyük. Morfem bölmesi karakter bölmesinden çok daha kaba, yani daha güvenli tarafta.
- **Makale Türkçe ve morfem bölmesi denemedi**, bu yüzden kendimiz test etmeliyiz.
- Ayrıca Türkçe için morfem uyumlu tokenizer öneren bir çalışma var: [TurkishTokenizer](https://arxiv.org/abs/2508.14292). Bizim sonucumuz bu tartışmaya doğrudan veri sağlar.

**A için kapı testi (H2, ~10 dk).**
- Ne yapılır: 30 pilot çifti zorla bölmeyle tam önbellekte çalıştırılır. Bölme [zeyrek](https://pypi.org/project/zeyrek) ile (Zemberek'in Python sürümü) ya da çift başına elle yapılır.
- Geçme koşulu: doğruluk %90 ve üstü, ve normal bölmeden en fazla 5 puan düşük.
- Geçerse: ana deneyde "bölme türü" (normal / morfem) bir faktör olur.

**B'nin dayanağı.** Etkinleştirme yamalama (activation patching) yorumlanabilirlik literatüründe standart: [Meng ve ark. 2022, nedensel izleme](https://arxiv.org/abs/2202.05262), [Geva ve ark. 2023, dikkat kesme](https://arxiv.org/abs/2304.14767). Biz bunu KV önbelleğinde ve tek bir ek token'ı için yaparız. İki ölçüm alırız:
- Yalnız ek token'ı takas edilir: **doğrudan** etki.
- Ek ve ondan sonraki token'lar takas edilir: **toplam** etki.

Aradaki fark, bilginin cümleye ne kadar yayıldığını gösterir. Hedefli silmede olumsuzluk için gördüğümüz şey buydu.

## 2. Hakemin "yapay" demeyeceği veri

**Taradıklarım.**
- [OneRuler](https://arxiv.org/abs/2503.01996): 26 dilli uzun bağlam testi. **Türkçe yok.**
- [Cetvel](https://arxiv.org/abs/2508.16431), [TurkBench](https://arxiv.org/abs/2601.07020), [TurkishMMLU](https://arxiv.org/abs/2407.12402): Türkçe, ama hepsi kısa metin.
- Kaggle: [MedTurkQuAD](https://www.kaggle.com/datasets/incidelen/medturkquad), Türkçe Vikipedi ve haber derlemleri var. Etiketli uzun bağlam soru seti yok.

Sonuç: **Türkçe için hazır, uzun bağlamlı, etiketli bir test seti yok.** Bu bizim için hem eksik hem fırsat: boşluğu biz dolduruyoruz. Tek bir veri seti hakemi susturmaz. Susturan şey, aynı sorunun birbirinden bağımsız kaynaklarda aynı cevabı vermesi (üçgenleme).

| Kaynak | Gerçeklik | Rolü | Not |
| --- | --- | --- | --- |
| **Gerçek TBMM metninde token düzeyi analiz** | Tamamen gerçek, iğne yok | Ana direk (Bölüm 3) | "Sıkıştırma Türkçe metinde ekli token'ları daha çok mu atıyor?" sorusunu iğnesiz cevaplar. |
| **TBMM'de yerinde oylama sonuçları** | Gerçek metin, gerçek bilgi | Gerçek kullanım testi | Tutanakta "...önergesi kabul edilmiştir / edilmemiştir" geçiyor. Soru önerge sahibinin adıyla sorulur, metne hiçbir şey eklenmez. Dikkat: sonuçların çoğu "kabul edilmedi" (sınıf dengesizliği). |
| **Sentetik minimal çiftler** (şimdiki) | Yapay iğne, gerçek samanlık | Nedensel, kontrollü ölçüm | RULER ve OneRuler da sentetik iğne kullanıyor; alanda kabul gören yöntem. |
| **[Belebele](https://huggingface.co/datasets/mteb/belebele) tur_Latn** | Gerçek pasaj, insan yazımı soru | Dış geçerlilik | 900 çoktan seçmeli soru, CC BY-SA 4.0. Pasaj başka pasajlar arasına gömülür. Cevabı ek ya da olumsuzluğa bağlı sorular etiketlenip ayrı raporlanır. |
| **[TurBLiMP](https://arxiv.org/abs/2506.13487)** (EMNLP 2025) | Dilbilimsel olarak kurulmuş Türkçe minimal çiftler | Şablon doğrulama | 16 olgu × 1000 çift. Hal (sözlüksel hal alan fiiller) ve olumsuzluk olguları var. Çiftler dilbilgisel / dilbilgisi dışı, yani anlam çifti değil, doğrudan iğne olmaz. Ama "taşıma fiili" karışıklığını çözmek için hangi fiil hangi hali alır listesini verir. |

Ek uyarı: OneRuler, sorulara "yok" seçeneği eklenince modellerin iğne varken bile sık sık "yok" dediğini buldu. Bizim C seçeneğimiz için bu bilinen bir risk. Önlemlerimiz:
- Tam önbellekte doğruluk kapısı.
- C'nin yerini değiştirmek (planda var).
- Serbest cevap doğrulaması (planda var).

Kök çiftlerindeki 6 "yok" bu yüzden ciddiye alınmalı.

## 3. Veri madenciliği kısmını sağlamlaştırmak

Risk: deney satırlarında hatayı bütçe ve yöntemle tahmin etmek zaten belli bir sonuç verir. Biçimbilim özellikleri bunun üstüne bir şey katmazsa madencilik bölümü süs gibi durur.

**Ana öneri: token düzeyi veri seti.**
- **Satır:** gerçek bir TBMM belgesindeki bir token (iğne yok).
- **Hedef:** sıkıştırmada tutulma oranı (katman × kafa üzerinden, 0–1) ya da tutuldu/atıldı.
- **Özellikler:**
  - Biçimbilim, zeyrek/Zemberek analizinden karakter konumuyla eşlenir: ek taşıyor mu, ek türü (hal, olumsuzluk, zaman, iyelik), kelime içinde kök mü ek mi, sözcük türü.
  - Genel: konum, kelime sıklığı, token uzunluğu, noktalama, cümle başı/sonu.
- **Boyut:** 54 belge × 8000 token ≈ 430 bin satır, her yöntem ve bütçe için. Belge başına bir ön doldurma yeter (~1 sn). Toplam birkaç dakika.
- **Kodu hazır gibi.** `press_kur` her katmanda tutulan token indekslerini zaten hesaplıyor. Bunları belge boyunca kaydetmek küçük bir değişiklik.
- **Soru:** "Konum ve sıklık sabitken, ek taşıyan token'lar daha mı çok atılıyor? Hangi ek türü?" Projenin başlığındaki soruyu iğnesiz ve gerçek metinde cevaplar.
- **Emsal:** [The Pitfalls of KV Cache Compression](https://arxiv.org/abs/2510.00231) kvpress ile aralık başına tutulma oranını ölçüp sıkıştırmanın bazı talimatları sistematik olarak attığını gösterdi. [FastGen (ICLR 2024)](https://arxiv.org/abs/2310.01801) dikkat kafalarının özel token ve noktalamaya odaklandığını buldu. Türkçe biçimbilimiyle bu analizi yapan çalışma bulamadım.
- **Dersin 16 adımına tam oturur.**
  - Kategorik → sayısal kodlama: ek türü, sözcük türü.
  - Normalizasyon: konum, sıklık.
  - Değerlendirme: karmaşıklık matrisi.
  - Yöntemler: lojistik regresyon ve gradyan artırma, belge bazında gruplu çapraz doğrulama, SHAP ile özellik önemi, Apriori ile "atıldı" kuralları.

**İkinci öneri: çift düzeyinde "kırılma bütçesi".** Her çift ve yöntem için cevabın ilk bozulduğu bütçe hedef değişken olur. Bütçe artık özellik değil, sonuç olur. "Bütçe düşünce hata artar" gibi belli sonuçlar modeli taşıyamaz. Çiftleri hata profillerine göre kümeleme de buraya eklenir.

**Zincir.** Biçimbilim → tutulma (token düzeyi) → anlam hatası (iğne düzeyi). Üç halka ayrı ayrı ölçülür. Rapor "ne atılıyor" ile "atılınca ne bozuluyor"u birbirine bağlar.

**Bonus: ek koruma.** Pitfalls makalesinde önemli token'ları koruma listesine almak (whitelist) bozulmayı azalttı. Biz de ek token'larını ya da iğne cümlesini koruyan basit bir kural deneriz ve hatanın düşüp düşmediğine bakarız. Bu uygulamaya dönük bir katkı olur; 2209'daki "yaygın etki" bölümü için de iyi.

## 4. Önerilen sıra

| Hafta | İş |
| --- | --- |
| H2 (şimdi) | `temiz_tarama` sonucu. Zorla bölme kapı testi. Token düzeyi kayıt kodu ve ilk 54 belgelik veri seti (SnapKV, birkaç bütçe). |
| H3 | Ana çift seti (TurBLiMP fiil listesiyle çeşitli hal çiftleri). TBMM oylama sonuçları seti. Bütçeler `temiz_tarama`ya göre yeniden seçilir. |
| H4 | Ana deney (normal / morfem bölme × soru önce / sonra seçimi). KV takası (hal eki). |
| H5 | Madencilik: token düzeyi model, kırılma bütçesi, kümeleme, Apriori. |
| H6 | Belebele dış geçerlilik, ikinci model, ek koruma bonusu. |

## Kaynaklar

- Zheng ve ark. 2025, Broken Tokens? https://arxiv.org/abs/2506.19004
- TurkishTokenizer, https://arxiv.org/abs/2508.14292
- Meng ve ark. 2022, Locating and Editing Factual Associations, https://arxiv.org/abs/2202.05262
- Geva ve ark. 2023, Dissecting Recall of Factual Associations, https://arxiv.org/abs/2304.14767
- Kim ve ark. 2025, OneRuler, https://arxiv.org/abs/2503.01996
- Cetvel, https://arxiv.org/abs/2508.16431 ; TurkBench, https://arxiv.org/abs/2601.07020 ; TurkishMMLU, https://arxiv.org/abs/2407.12402
- Belebele (HF), https://huggingface.co/datasets/mteb/belebele
- Başar ve ark. 2025, TurBLiMP, https://arxiv.org/abs/2506.13487 (veri: github.com/ezgibasar/turblimp)
- Chen ve ark. 2025, The Pitfalls of KV Cache Compression, https://arxiv.org/abs/2510.00231
- Ge ve ark. 2024, FastGen, https://arxiv.org/abs/2310.01801
- zeyrek, https://pypi.org/project/zeyrek ; zemberek-python, https://pypi.org/project/zemberek-python
- MedTurkQuAD (Kaggle), https://www.kaggle.com/datasets/incidelen/medturkquad
