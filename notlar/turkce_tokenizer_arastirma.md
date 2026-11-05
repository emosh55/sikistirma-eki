# Türkçe tokenizer'lı üretici modeller: kısa araştırma (5 Kasım 2026)

Amaç: ekleri daha sık ayrı token yapan bir üretici (decoder) modelde ek, KV sıkıştırmada daha az mı kaybolur? (ileride yapılabilecek deney). Kaynaklar web'den okundu; tablo sayıları kısmen özetlerden, kullanmadan önce asıl metinden kontrol edilmeli.

| Kaynak | Ne | Üretici model? | Bize faydası |
| --- | --- | --- | --- |
| Toraman, Yilmaz, Şahinuç, Ozcelik (2023), ACM TALLIP 22(4), doi:10.1145/3578707 | Zemberek tabanlı biçimbilimsel tokenizer, RoBERTa-medium (42M) sıfırdan | Hayır (kodlayıcı) | Kaynak: bölme eğitimle gelince model çalışıyor; BPE/WordPiece'ın biraz gerisinde |
| Kaya, Tantuğ (2024), Intelligent Systems with Applications 21, 200335, doi:10.1016/j.iswa.2024.200335 | WordPiece 8K–256K, Zemberek etiketleri token olarak | Hayır (BERT) | Biçimbilimsel etiketler yüzey biçimlerinden iyi değil |
| Altinok (2026), arXiv:2602.06942 | Türkçe alt-kelime stratejileri, sözlük × veri × biçimbilim | Belirsiz (yalnız özet okundu) | Güncel, sistematik karşılaştırma; ilgili çalışma |
| Şakar (2026), Morpheus, arXiv:2606.18717 | Biçimbilim farkında, kayıpsız sinirsel tokenizer (50K) | Yalnız 58M deneme GPT'leri (512 token); ağırlıklar henüz yayımlanmadı | İleride: biçimbilimsel tokenizer'lı üretici model bu tür bir tokenizer'la eğitilebilir |
| VNGRS Kumru-2B / Kumru-2B-Base (2025), Hugging Face, Apache-2.0 | Türkçe için sıfırdan eğitilmiş üretici model, Türkçe BPE (50 176), Mistral-v0.3 mimarisi (kayan pencere kapalı), bağlam 8192 | **Evet**, sohbet sürümü var | En uygun aday: kvpress ile çalışabilir; tokenizer Türkçeye göre, ekleri Qwen'den farklı bölüyor olabilir |

**Sonuç:** Biçimbilimsel tokenizer'la eğitilmiş, yayımlanmış bir Türkçe üretici model bulamadık. En yakın uygulanabilir aday Kumru-2B: Türkçe BPE ile sıfırdan eğitilmiş, 8K bağlam, standart transformers ile yükleniyor. Önerilen ilk adım (GPU gerekmez, birkaç dakika): Kumru ve Qwen tokenizer'larıyla test çiftlerindeki eklerin ayrı token olma oranını karşılaştırmak. Kumru ekleri belirgin biçimde daha sık ayırıyorsa ana testi Kumru ile tekrarlamak anlamlı (2B küçük: ön kontrol kuralı önemli).
