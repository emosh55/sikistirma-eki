"""Olumsuzluk etiketi düzeltmesi (14 Aralık, notlar/ana_altyapi.md §35). GPU gerekmez.

Sorun: zeyrek -ma/-me ile biten isim-fiilleri ("ödeme", "açılma", "satmaya", "olmam") çoğu zaman önce olumsuz
emir / istek kipi (Neg+Imp, Neg+Opt) olarak öneriyor; deney/ozellik.py eşit ekli çözümlemelerde ilk öneriyi aldığı
için bu kelimeler olumsuzluk eki taşıyor diye işaretlenmişti. Düzeltme deney/ozellik.py'de (eşitlikte
olumsuzluksuz, sonra isim-fiilli çözümleme). Bu betik bütün dosyayı yeniden üretmez: yalnız eski dosyada olumsuzluk
taşıyan kelimelerin satırlarını yeni çözümlemeyle değiştirir. Böylece önce/sonra farkı yalnız bu kelimelerden gelir
(zeyrek eşit çözümlemeleri süreçten sürece farklı sırayla verebildiği için tam yeniden üretim başka kelimelerde de
küçük, ilgisiz farklar yaratıyor).

Çıktı: sonuclar/token_ozellik*.csv.gz (yerinde), sonuclar/madencilik/olumsuzluk_duzeltme.csv (kelime başına önce/sonra).
    python analiz/olumsuzluk_duzelt.py
"""
import glob
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, "deney")
from ozellik import KELIME, Cozumleyici, belge_ozellik, kucuk, metni_kur  # noqa: E402

coz = Cozumleyici()
ozet = []
for bolum, klasor, dosya in [("kesif", "sonuclar/token_kayit", "sonuclar/token_ozellik.csv.gz"),
                             ("dogrulama", "sonuclar/token_kayit_dogrulama", "sonuclar/token_ozellik_dogrulama.csv.gz")]:
    eski = pd.read_csv(dosya, keep_default_na=False, na_values=[""])
    if "olumsuz_duzeltildi" in eski:
        print(bolum, "zaten düzeltilmiş"); continue
    belgeler = [pd.read_csv(f, usecols=["belge_id", "belge_poz", "token_id", "metin", "kar_bas", "kar_son"],
                            keep_default_na=False) for f in sorted(glob.glob(f"{klasor}/*.csv.gz"))]
    siklik = Counter()
    for d in belgeler:
        siklik.update(kucuk(m.group()) for m in KELIME.finditer(metni_kur(d)))
    yeni = pd.concat([belge_ozellik(d, coz, siklik) for d in belgeler], ignore_index=True)
    yeni = yeni.set_index(["belge_id", "belge_poz"]).reindex(pd.MultiIndex.from_frame(eski[["belge_id", "belge_poz"]]))
    yeni = yeni.reset_index()
    hedef = (eski.tur == "kelime") & (eski.kelime_olumsuz == 1)
    sut = ["n_analiz", "kok", "pos", "kelime_ek_sayisi", "kelime_hal", "kelime_olumsuz", "kok_payi", "ek_var", "ekler",
           "hal_eki", "olumsuzluk_eki", "zaman_eki", "iyelik_eki", "cogul_eki"]
    once = eski.loc[hedef, ["belge_id", "kelime", "ekler", "kelime_olumsuz", "kelime_hal"]].copy()
    duz = eski.copy()
    duz.loc[hedef, sut] = yeni.loc[hedef, sut].to_numpy()
    duz["olumsuz_duzeltildi"] = (hedef & (duz.kelime_olumsuz != eski.kelime_olumsuz)).astype(int)
    d = once.assign(yeni_ekler=duz.loc[hedef, "ekler"], yeni_olumsuz=duz.loc[hedef, "kelime_olumsuz"],
                    yeni_hal=duz.loc[hedef, "kelime_hal"], bolum=bolum)
    ozet.append(d)
    duz.to_csv(dosya, index=False, compression="gzip")
    k = eski.tur == "kelime"
    print(f"{bolum}: olumsuz işaretli kelime token'ı {int(hedef.sum())} -> {int((duz.kelime_olumsuz == 1).sum())}; "
          f"olumsuzluk eki token'ı {int(eski.olumsuzluk_eki.sum())} -> {int(duz.olumsuzluk_eki.sum())}; "
          f"hal eki token'ı {int(eski.hal_eki.sum())} -> {int(duz.hal_eki.sum())}")
if ozet:
    t = pd.concat(ozet)
    t["kelime"] = t.kelime.str.lower()
    t = (t.groupby(["bolum", "kelime", "ekler", "yeni_ekler", "kelime_olumsuz", "yeni_olumsuz", "yeni_hal"], dropna=False)
         .size().rename("token").reset_index().sort_values(["bolum", "token"], ascending=[True, False]))
    t.to_csv("sonuclar/madencilik/olumsuzluk_duzeltme.csv", index=False)
