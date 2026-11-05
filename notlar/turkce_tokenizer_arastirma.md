# Türkçe tokenizer'lı üretici modeller ve biçimbilimsel tokenlaşma: araştırma (5 Kasım 2026)

Soru (ileride yapılabilecek deney): ekleri daha sık ayrı token yapan bir üretici (decoder) modelde ek, KV sıkıştırmada daha az mı kaybolur? Bunun için hangi modeller ve tokenizer'lar var?

Yöntem: web araması (model listeleri, arXiv, ACL Anthology, Hugging Face model kartları). Bazı sayılar sayfa özetlerinden alındı (aşağıda "özet" diye işaretli); rapora koymadan önce asıl metinden kontrol edilmeli.

## 1. Türkçe üretici modeller

| Model | Kuruluş | Boyut | Nasıl eğitildi | Tokenizer | Bağlam | Lisans |
| --- | --- | --- | --- | --- | --- | --- |
| **Kumru-2B** (`vngrs-ai/Kumru-2B`, `-Base`) | VNGRS (2025) | 2B | **Sıfırdan**, 500 GB / 300B token, Mistral-v0.3 mimarisi (kayan pencere kapalı) | **Kendi Türkçe BPE'si**, 50 176 | **8192** | Apache-2.0 |
| Kumru-7B | VNGRS | 7,4B | Sıfırdan | Aynı | ? | Açık olup olmadığı doğrulanamadı |
| cosmosGPT Medium/Large | YTÜ Cosmos (2024) | 355M / 774M | Sıfırdan (GPT-2) | Kendi, 50 257 | 1024 | belirtilmemiş |
| Hamza small–xlarge | KU KUIS (2024) | 124M–1,3B | Sıfırdan (GPT-2) | belirtilmemiş | 1024 | belirtilmemiş |
| Kanarya-2B / 750M (`asafaya/kanarya-2b`) | asafaya | 2B | Sıfırdan (GPT-J), OSCAR + mC4 | 32 768 | 2048 | Apache-2.0 |
| **Trendyol-LLM-8B-T1** (`Trendyol/Trendyol-LLM-8B-T1`) | Trendyol | 8B | **Qwen3-8B'den** Türkçe eğitim | Qwen3'ünkü (değiştirildiği yazmıyor) | 32K | Apache-2.0 |
| Turkish-Llama-8b (`ytu-ce-cosmos/Turkish-Llama-8b-v0.1`) | YTÜ Cosmos | 8B | Llama-3-8B tam ince ayar | belirtilmemiş | belirtilmemiş | llama3 |
| WiroAI turkish-llm-9b | WiroAI | 9B | Gemma-2-9B, LoRA | belirtilmemiş | belirtilmemiş | gemma |
| Turkcell-LLM-7b, Trendyol-LLM-7b, SambaLingo-Turkish, Commencis-LLM, HamzaMistral | çeşitli | 7B | Llama-2 / Mistral'den | bazıları sözlüğü genişletmiş (SambaLingo 57 000, özet) | çoğu belirtilmemiş | çeşitli |

Kaynaklar: [awesome-turkish-language-models](https://github.com/kesimeg/awesome-turkish-language-models), [cosmosGPT](https://arxiv.org/abs/2404.17336), [Bridging the Bosphorus (MRL 2024)](https://aclanthology.org/2024.mrl-1.21.pdf), [Optimizing LLMs for Turkish](https://arxiv.org/abs/2412.02775), [Kumru-2B](https://huggingface.co/vngrs-ai/Kumru-2B), [Kumru yazısı](https://medium.com/vngrs/kumru-llm-34d1628cfd93), [Trendyol-LLM-8B-T1](https://huggingface.co/Trendyol/Trendyol-LLM-8B-T1), [Kanarya-2B](https://huggingface.co/asafaya/kanarya-2b).

**Biçimbilimsel tokenizer'la eğitilmiş, yayımlanmış bir Türkçe üretici model bulunamadı.** 8K bağlamı olan ve Türkçe tokenizer'la sıfırdan eğitilen tek model Kumru-2B.

## 2. Türkçe tokenizer çalışmaları

- **Toraman, Yilmaz, Şahinuç, Ozcelik (2023)**, ACM TALLIP 22(4), doi:10.1145/3578707. Zemberek tabanlı biçimbilimsel tokenizer, RoBERTa-medium sıfırdan; BPE/WordPiece'a yakın, çoğu görevde biraz geride. Kodlayıcı.
- **Kaya, Tantuğ (2024)**, Intelligent Systems with Applications 21, 200335, doi:10.1016/j.iswa.2024.200335. BERT; Zemberek etiketlerini token yapmak yüzey biçimlerinden iyi değil. Kodlayıcı.
- **Bayram ve ark. (2025)**, *Tokenization Standards for Linguistic Integrity: Turkish as a Benchmark*, arXiv:2502.07057. Ölçütler: %TR (geçerli Türkçe token payı), %Pure (saf kök/ek token payı). TR-MMLU'da: gemma-2 48,63 / 37,05; llama-3.1 45,80 / 30,91; **Qwen2.5 40,33 / 30,15**; aya-expanse 50,67 / 32,96. Yani Qwen tokenizer'ı Türkçe için en kötülerden.
- **Bayram ve ark. (2025)**, *Tokens with Meaning: A Hybrid Tokenization Approach for Turkish*, arXiv:2508.14292. Sözlüğe dayalı kök + ek tokenizer (22 231 kök, 72 ek kimliği / 177 yüzey biçimi, BPE yedeği, ses uyumu kuralları); %TR 90,29, %Pure 85,80. Yalnız gömme (embedding) modellerinde denenmiş (özet). Tokenizer açık: HF `alibayram/turkish-mft-tokenizer`, PyPI `turkish-tokenizer`.
- **Altinok (2026)**, arXiv:2602.06942. Türkçe WordPiece, sözlük × veri × biçimbilim, BERT tarzı kodlayıcı; kod ve modeller açık (`turkish-nlp-suite`).
- **Şakar (2026)**, *Morpheus*, arXiv:2606.18717. Kayıpsız, biçimbilim farkında sinirsel tokenizer (50K). Yalnız 58M'lik deneme GPT'leri (512 token); BPC'de byte-BPE'nin biraz gerisinde (1,451 / 1,411); ağırlıklar henüz yayımlanmadı. MIT.

## 3. Genel biçimbilimsel tokenizer çalışmaları (üretici modeller)

- **MorphBPE** (Asgari ve ark., 2025, arXiv:2502.00894): biçimbirim sınırını aşan birleştirmeyi yasaklayan BPE; 300M ve 1B üretici modeller (İngilizce, Rusça, Macarca, Arapça; Türkçe yok). Biçimbilimsel tutarlılık çok daha iyi (Macarca 0,87 / 0,13), kayıp biraz düşük.
- **MorphPiece** (Jabbar, 2023, arXiv:2307.07262): biçimbilimsel tokenizer'lı "MorphGPT", İngilizce; GPT-2'den çoğu ölçütte iyi (yalnız özet okundu).
- **Chowdhury, Woolf (MeLLM 2026)**: 50M GPT-2, İngilizce/Macarca/Çince; MorphBPE bit/bayt'ta BPE'den **biraz kötü**.
- **Táboas García ve ark. (EMNLP 2025)**: İspanyolca, biçimbilimsel ön bölme + BPE, RoBERTa; dil bilgisi uyumu ve LAMBADA'da kazanç (kodlayıcı).
- **Vemula ve ark. (IJCNLP-AACL 2025 SRW)**: Telugu; Unigram > BPE, ön bölme BPE'ye yardım ediyor (kodlayıcı).

Özet: biçimbilimsel tokenizer'ların üretici modellerdeki sonucu karışık; tutarlılık artıyor, dil modelleme kaybı aşağı yukarı aynı.

## 4. Tokenlaşma / dil ile KV sıkıştırma ilişkisi

Doğrudan bir çalışma bulunamadı (KV sıkıştırmanın Türkçe ya da eklemeli dillerde, dil bilgisi işaretleri üzerindeki etkisi). Yakın olanlar: Petrov ve ark. (NeurIPS 2023, arXiv:2305.15425) ve Ahia ve ark. (2023, arXiv:2305.13707): aynı metin dillere göre çok farklı sayıda token tutuyor (bağlam maliyeti); Chen ve ark. (2025, arXiv:2510.00231): sıkıştırmada bazı talimatlar tamamen yok sayılıyor; MiKV (arXiv:2402.18096): atılan kayıtları düşük hassasiyette tutmak kaybı azaltıyor (bizim "koruma" fikrine alternatif). KV-CoRE (arXiv:2602.05929) daha önce not edilmişti. Bu boşluk bizim çalışmanın yeniliğini destekliyor.

## 5. İleriye dönük öneri

1. **Ucuz ilk adım (GPU gerekmez):** test çiftlerinde ek, şu tokenizer'larda ne sıklıkla ayrı token oluyor: Qwen3, Llama-3.1, Kumru, Bayram'ın TurkishTokenizer'ı. Ölçüt: fark token'ının yalnız eki kapsaması.
2. **Model merdiveni (ileride, GPU):**
   - Qwen3-8B ↔ **Trendyol-LLM-8B-T1**: aynı tokenizer, Türkçe yetkinliği farklı → tokenizer sabitken Türkçe eğitimin etkisi.
   - **Kumru-2B**: Türkçe BPE, sıfırdan → tokenizer'ın etkisi (boyut farkı karışık; ön kontrol kuralı önemli).
   - Biçimbilimsel tokenizer'lı üretici model yok: TurkishTokenizer ya da Morpheus ile küçük bir model eğitmek ayrı bir proje (TÜBİTAK sonrası).

## 6. Sorular ve cevaplar (5 Kasım, Emre)

**Neden ana model Qwen3, Gemma değil?** Ekim'de seçim tokenizer kalitesine göre yapılmadı (bu ölçüt o zaman bilinmiyordu); ölçüt kvpress desteği, 8K bağlamla 4090'a sığması ve Türkçeyi okuması (smoke testi). Gemma-2/3 katmanlarının çoğunda kayan pencereli (yerel) dikkat kullanıyor: o katmanlar zaten eski token'ları atıyor, "sıkıştırma neyi attı" sorusu bulanıklaşır. Tokenizer farkı büyük değil (Bayram ve ark. 2025, Qwen2.5 %TR 40,33; Llama-3.1 45,80; Gemma-2 48,63; Qwen3'ün tokenizer'ı muhtemelen Qwen2.5 ile aynı, doğrulanmadı) ve Llama-3.1'de (§18) aynı yönde sonuç çıktı. Raporda: "tokenizer seçimi bir sınırlılık; başka tokenizer'lı modelde (Llama) yön aynı."

**Biçimbilimsel tokenizer'lı üretici model boşluğu TÜBİTAK'ta nasıl kullanılır?** Sıfırdan model eğitmek 12 000 TL / 12 ay ile gerçekçi değil, söz verilmemeli. (1) Özgün değer: KV sıkıştırma × Türkçe biçimbilim çalışması yok (önceki literatür kontrolü de bunu buldu); biçimbilimsel tokenizer'lı Türkçe üretici model de yok. (2) Proje içinde yapılabilir: tokenizer'ı farklı modelleri karşılaştırmak (Qwen3-8B ↔ Trendyol-LLM-8B-T1 aynı tokenizer; Kumru-2B Türkçe tokenizer), bütçedeki A100 saatleriyle. (3) Yaygın etki / sonraki adım: biçimbilimsel tokenizer'lı (ör. TurkishTokenizer, Morpheus) bir model eğitip aynı testi tekrarlamak. Dikkat: Mekala ve ark. (2025, arXiv:2505.20276) ağırlık nicemlemenin İngilizce dışı uzun bağlamda daha çok zarar verdiğini göstermiş; "dile bağlı sıkıştırma zararını ilk biz gösterdik" denmemeli.

**Tokenizer karşılaştırması (GPU gerekmez):** `analiz/tokenizer_karsilastirma.ipynb` → `sonuclar/tokenizer_karsilastirma.csv`. Test iğnelerinde ekin başında token sınırı var mı (ek_sinirda), ek tek token mı (ek_tek), kelime başına token.

## 7. Tokenizer karşılaştırması sonucu (5 Kasım)

`sonuclar/tokenizer_karsilastirma.csv` (test iğneleri, hal 108 satır, olumsuzluk 63 satır). TurkishTokenizer atlandı (uzak kod çalıştırma istiyor, incelenmedi).

| | hal: ekin başında sınır | olumsuzluk: ekin başında sınır | iğnede token / kelime |
| --- | --- | --- | --- |
| Qwen3-8B | 0,25 | 0,76 | 3,04 |
| Trendyol-8B-T1 | 0,25 (Qwen ile birebir aynı) | 0,76 | 3,04 |
| Llama-3.1-8B | 0,22 | 0,57 | 2,72 |
| Gemma-2-9B | 0,22 | 0,71 | 2,62 |
| Kumru-2B | **0,44** | 0,60 | **1,94** |

- Trendyol'un tokenizer'ı bu cümlelerde Qwen3 ile bire bir aynı (doğrulandı): Qwen3 ↔ Trendyol karşılaştırmasında tokenizer sabit.
- Kumru hal ekinde ekin başına sınırı Qwen'in neredeyse iki katı sık koyuyor (liman|dan, havuz|a) ve kelimeyi daha az parçaya bölüyor. Olumsuzlukta fark yok (Qwen daha sık).
- Llama ve Gemma Qwen'e yakın: Qwen'in tokenizer'ı bu ölçütte belirgin kötü değil.
- `ek_tek` sütunu Kumru'da hep 0 çıktı, bölmelerde ek ayrı görünse de (giriş|e). Muhtemelen Kumru'nun ofset (konum) bilgisi kelime sonunu farklı veriyor; Kumru için ek_tek güvenilmez, ek_sinirda kullanılmalı (kontrol edilmedi).
- Sonuç: tokenizer'ı farklı model denemek için en anlamlı aday Kumru-2B (hal ekinde ek sınırı daha sık).
