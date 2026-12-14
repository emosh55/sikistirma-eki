"""Ön kayıtlı token testleri (H-T1–H-T5, notlar/token_onkayit.md) düzeltilmiş olumsuzluk etiketiyle (§35).
Test kodu deney/token_dogrulama.py'deki ile aynı; yalnız token_ozellik dosyaları yeni (ozellik.py eşitlik kuralı + olumsuzluk_duzelt.py).
Çıktı: sonuclar/token_dogrulama_duzeltilmis.txt"""
import sys, warnings, contextlib, io
sys.path.insert(0, "deney"); warnings.filterwarnings("ignore")
from token_dogrulama import veri, testler

SUT = ["hipotez", "ort_fark", "ga_alt", "ga_ust", "eksi_belge", "n_belge", "p_holm", "karar"]
satir = []
for ad, kayit, oz in [("Keşif (54 belge)", "sonuclar/token_kayit", "sonuclar/token_ozellik.csv.gz"),
                      ("Doğrulama (48 belge)", "sonuclar/token_kayit_dogrulama", "sonuclar/token_ozellik_dogrulama.csv.gz")]:
    with contextlib.redirect_stdout(io.StringIO()):
        t = testler(veri(kayit, oz))
    satir += [f"== {ad}, bütçe 4096, düzeltilmiş olumsuzluk etiketi", t[[c for c in SUT if c in t.columns]].to_string(index=False), ""]
metin = "\n".join(satir)
open("sonuclar/token_dogrulama_duzeltilmis.txt", "w").write(metin + "\n")
print(metin)
