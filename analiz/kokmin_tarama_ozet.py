# Tek harf farklı kök çiftleri: tarama özeti (KEŞİF, 27 Kasım; §29). Yalnız tam önbellek + iğnesiz koşusu.
# Her çift için: fark token sayısı (iki sürüm), tam önbellekte yuvarlanmamış ayrım (3 konum ortalaması), K3 durumu.
# Seçim ölçütü (önceden yazıldı): iki sürümde de fark_tok == 1, iğnesiz elemeden geçer, tam önbellekte en az bir
# konumda doğru ve ayrım >= 4,4 (K3), ayrım_ham_tam <= 16 (halin aralığı, §29: hal medyanı 9,2, üst çeyreği 12,6).
# Çalıştır: python analiz/kokmin_tarama_ozet.py sonuclar/kokmin_tarama.csv
import sys
import numpy as np
import pandas as pd

DOSYA = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/kokmin_tarama.csv"
E_, ESIK_AYRIM, ESIK_IGNESIZ, UST_GUVEN = 1e-4, 4.4, 0.9, 16.0
d = pd.read_csv(DOSYA, low_memory=False)
ig = d[d.yontem == "ignesiz"]
ignesiz_cikan = set(ig[ig[["p_dogru", "p_karsi"]].max(axis=1) > ESIK_IGNESIZ].cift_id)
t = d[d.yontem == "tam"].copy()
for c in ["lp_dogru", "lp_karsi", "fark_tok"]:
    t[c] = pd.to_numeric(t[c], errors="coerce")
v1 = t.surum == "v1"
ps0, ps1 = np.where(v1, t.p_dogru, t.p_karsi), np.where(v1, t.p_karsi, t.p_dogru)
t["L"] = np.log((ps0 + E_) / (ps1 + E_))
t["L_ham"] = np.where(v1, t.lp_dogru - t.lp_karsi, t.lp_karsi - t.lp_dogru)
t["dogru"] = t.cevap == "dogru"
w = t.pivot_table(index=["cift_id", "konum"], columns="surum", values=["L", "L_ham", "dogru"], aggfunc="first")
w.columns = ["_".join(c) for c in w.columns]
w = w.dropna().reset_index()
w["ayrim"], w["ayrim_ham"] = w.L_v1 - w.L_v2, w.L_ham_v1 - w.L_ham_v2
w["k3"] = w.dogru_v1.astype(bool) & w.dogru_v2.astype(bool) & (w.ayrim >= ESIK_AYRIM)
ft = t.groupby(["cift_id", "surum"]).fark_tok.first().unstack()
ozet = w.groupby("cift_id").agg(ayrim_ham=("ayrim_ham", "mean"), ayrim_ham_min=("ayrim_ham", "min"),
                                k3_konum=("k3", "sum")).join(ft.rename(columns={"v1": "fark_tok_v1", "v2": "fark_tok_v2"}))
ozet["ignesiz_cikti"] = ozet.index.isin(ignesiz_cikan)
ozet["tek_token"] = (ozet.fark_tok_v1 == 1) & (ozet.fark_tok_v2 == 1)
ozet["secildi"] = ozet.tek_token & ~ozet.ignesiz_cikti & (ozet.k3_konum > 0) & (ozet.ayrim_ham <= UST_GUVEN)
ozet = ozet.sort_values("ayrim_ham")
pd.set_option("display.width", 200)
print(f"=== {DOSYA}: {len(ozet)} çift")
print(ozet.round(2).to_string())
print(f"\ntek token farklı: {ozet.tek_token.sum()}, iğnesizde çıkan: {ozet.ignesiz_cikti.sum()}, "
      f"K3'ten geçen (en az bir konum): {(ozet.k3_konum > 0).sum()}")
print("tam önbellek ayrımı (yuvarlanmamış), çeyrekler:", ozet.ayrim_ham.quantile([0, .25, .5, .75, 1]).round(1).tolist(),
      "| hal (test, §29): [4,7; 7,6; 9,2; 12,6; 25,0]")
print(f"SEÇİLEN: {ozet.secildi.sum()} çift ->", ", ".join(ozet.index[ozet.secildi]))
ozet.to_csv(DOSYA.replace(".csv", "_ozet.csv"))
