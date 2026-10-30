# Sıkıştırma Eki Siler mi?

**Türkçede KV Önbellek Hatalarının Veri Madenciliğiyle Analizi** · Veri Madenciliği dersi projesi, Ekim–Aralık 2026

Büyük dil modelleri uzun metinleri okurken her token için bir "anahtar–değer" (KV) kaydı tutar. Bellek yetmeyince bu önbellek sıkıştırılır ve kayıtların bir kısmı atılır. Bu projede şu sorulara cevap arıyoruz: Sıkıştırma Türkçede anlamı değiştiren ekleri ("ödendi / ödendi**me**di", "depo**ya** / depo**dan**") siliyor mu? Hatalar, genel göstergelerin ötesinde biçimbilimsel özelliklerle açıklanabiliyor mu?

## Yöntem (kısaca)

1. Uzun bir TBMM tutanağının içine tek bir cümle ("iğne") saklanır. Her çiftin iki sürümü vardır, aralarındaki tek fark bir ektir.
2. Modelin (Qwen3-8B) önbelleği [kvpress](https://github.com/NVIDIA/kvpress) ile sıkıştırılır: SnapKV, StreamingLLM ve farklı bütçeler.
3. Soru sıkıştırmadan **sonra** sorulur ve üç seçeneklidir: doğru sürüm / öbür sürüm / **"Metinde bu bilgi yok"**.
   Cevap üç gruptan birine girer: *doğru*, *karşı* (ek kayboldu, öbür sürüm okundu) ya da *yok* (cümle bütünüyle kayboldu).
4. Sonuç tablosunda (her satır bir çalıştırma) hata türü, genel özelliklerle (bütçe, konum, tutulma oranı) ve biçimbilimsel özelliklerle tahmin edilir ve iki model karşılaştırılır.

## Şu ana kadar (pilot, 30 Ekim)

- Tam önbellekte model 30 çiftin 30'unu da biliyor.
- **Hal eki:** SnapKV'de model kökü hatırlayıp eki karıştırabiliyor ("şantiye**den**" yerine "şantiye**ye**", 16 durum).
- **Olumsuzluk ve kök:** ek tek başına kaybolmuyor, cümlenin bilgisi bütünüyle gidiyor ("metinde yok").
- Tek tutanak ve kategori başına 10 çift üzerinden. Ana deneyde TBMM'den çok sayıda belgeyle doğrulanacak.

Ayrıntılar ve verilen kararlar: [`notlar/pilot_karari.md`](notlar/pilot_karari.md)

## Klasörler

| Klasör | İçerik |
| --- | --- |
| `deney/` | Deney kodu: `dongu.py` (A/B pilot döngüsü), `uc_secenek.py` (üç seçenekli soru), `hedefli_sil.py` (token'ları elle silme), `tbmm_indir.py` (tutanak temizleme), `token_ek.py`, `model_ayir.py`, `smoke.py` |
| `analiz/` | Jupyter notebook'ları: TBMM ön işleme, pilot analizi, hedefli silme, üç seçenek denemeleri |
| `veri/` | Çift dosyaları (`*.jsonl`), TBMM künyesi. `veri/ham/` ve `veri/html/` GitHub'da yok, notebook ile yeniden üretilir |
| `sonuclar/` | Deney çıktıları (CSV) |
| `notlar/` | Önceden kayda geçirilen kararlar (`kararlar.md`, `kararlar_ek.md`) ve pilot kararı |

## Kurulum

```bash
python -m venv ~/venvs/kvp && source ~/venvs/kvp/bin/activate
pip install -r requirements.txt
pip install notebook ipykernel && python -m ipykernel install --user --name kvp
```

RTX 4090 (24 GB) üzerinde çalışıyor. Qwen3-8B, 8K bağlamda en çok ~18,4 GB bellek kullanıyor.

## Çalışma düzeni

- Kod ve sonuçlar bu repoda. İki bilgisayar (4090'lı laboratuvar bilgisayarı ve kişisel bilgisayar) arasındaki tek ortak nokta GitHub.
- Çalışmaya başlarken `git pull`, bitirirken `git add -A && git commit -m "..."; git pull --no-rebase --no-edit; git push`.
- Kısa koşular ve analizler `analiz/` altındaki notebook'larda. 30 dakikadan uzun koşular `tmux` içinde betikle yapılıyor.
- Eşikler ve okuma kuralları deneyden **önce** `notlar/` altına yazılıyor. Sonuçlar görüldükten sonra yapılan değişiklikler gerekçesiyle ayrıca belirtiliyor.
