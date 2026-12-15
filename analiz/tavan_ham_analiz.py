# Tavan incelemesi (KEŞİF, ön kayıt dışı; 24 Kasım). Bağımsız inceleme B1 / §25 "hâlâ açık" maddesi.
# Sorun: test.csv'de olasılıklar 4 basamağa yuvarlanmış, L = log((p0 + 1e-4) / (p1 + 1e-4)) en çok 9,21, ayrım en çok 18,42.
# Kökün çoğu tam önbellekte bu tavanda, kaybı görünmüyor. Yeni koşu (analiz/tavan_ham.ipynb) yuvarlanmamış log olasılıkları
# (lp_dogru, lp_karsi) kaydediyor. Burada ayrım bunlarla, E eklenmeden hesaplanıyor: L_ham = log p0 − log p1.
# Eleme ön kayıtla aynı (iğnesiz + K3, eski yuvarlanmış ölçüyle), yani çift kümesi test.csv ile aynı.
# Çalıştır: python analiz/tavan_ham_analiz.py sonuclar/tavan_ham.csv sonuclar/test.csv > sonuclar/tavan_ham_cikti.txt
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

DOSYA = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/tavan_ham.csv"
ESKI = sys.argv[2] if len(sys.argv) > 2 else "sonuclar/test.csv"
E, ESIK_AYRIM, ESIK_IGNESIZ, TAVAN = 1e-4, 4.4, 0.9, 18.3
UST = (5120, 7168)
YONTEMLER = ["snapkv", "expected"]
B, TOHUM = 2000, 0
ANAHTAR = ["cift_id", "surum", "konum", "yontem", "butce"]

d = pd.read_csv(DOSYA, low_memory=False)
d["butce"] = d.butce.fillna(0)

# --- 0. Yeniden üretim kontrolü: yuvarlanmış sütunlar eski koşuyla aynı mı?
e = pd.read_csv(ESKI, low_memory=False, usecols=ANAHTAR + ["p_dogru", "p_karsi", "p_yok", "cevap"])
e["butce"] = e.butce.fillna(0)
for x in (d, e):
    x["konum"] = x.konum.fillna("")
    x["surum"] = x.surum.fillna("")
m = d.merge(e, on=ANAHTAR, suffixes=("", "_eski"))
fark = (m[["p_dogru", "p_karsi", "p_yok"]].to_numpy() - m[["p_dogru_eski", "p_karsi_eski", "p_yok_eski"]].to_numpy())
print(f"=== {DOSYA}\nYeniden üretim: {len(m)} / {len(d)} satır eski koşuyla eşleşti; "
      f"en büyük olasılık farkı {np.abs(fark).max():.4f}; cevabı değişen satır {(m.cevap != m.cevap_eski).sum()}")
print("(0,0001 civarı fark yuvarlamadan gelir; daha büyükse koşu eskisiyle aynı değil, Claude'a yaz)")

d["grup"] = np.select([d.ek_turu == "e/den", d.kategori == "olumsuzluk", d.kategori == "kok", d.kategori == "yokluk_eki"],
                      ["hal", "olumsuzluk", "kok", "yokluk"], "hal_yakin")
ig = d[d.yontem == "ignesiz"]
cikan = set(ig[ig[["p_dogru", "p_karsi"]].max(axis=1) > ESIK_IGNESIZ].cift_id)
d = d[(d.yontem != "ignesiz") & ~d.cift_id.isin(cikan) & d.grup.isin(["hal", "kok", "olumsuzluk"])].copy()

# Yuvarlanmamış log olasılık. Boşsa olasılık çift hassasiyette bile 0 (çok nadir): en küçük gözlenen değerle doldurulur.
for c in ["lp_dogru", "lp_karsi"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
bos = d[["lp_dogru", "lp_karsi"]].isna().sum().sum()
alt = np.nanmin(d[["lp_dogru", "lp_karsi"]].to_numpy())
d[["lp_dogru", "lp_karsi"]] = d[["lp_dogru", "lp_karsi"]].fillna(alt)
print(f"Boş log olasılık: {bos} (en küçük değerle, {alt:.1f}, dolduruldu)")

v1 = d.surum == "v1"
ps0, ps1 = np.where(v1, d.p_dogru, d.p_karsi), np.where(v1, d.p_karsi, d.p_dogru)
d["L"] = np.log((ps0 + E) / (ps1 + E))                                       # eski ölçü
d["L_ham"] = np.where(v1, d.lp_dogru - d.lp_karsi, d.lp_karsi - d.lp_dogru)  # yeni ölçü
tam = d[d.yontem == "tam"]
d = d.merge(tam[(tam.cevap == "dogru") & (tam[["p_dogru", "p_karsi", "p_yok"]].max(axis=1) >= 0.5)][["cift_id", "surum", "konum"]], on=["cift_id", "surum", "konum"])   # K3 (1)

w = d.pivot_table(index=["cift_id", "grup", "sablon_id", "konum", "yontem", "butce"], columns="surum",
                  values=["L", "L_ham"]).dropna().reset_index()
w.columns = ["_".join(c).strip("_") for c in w.columns]
w["ayrim"], w["ayrim_ham"] = w.L_v1 - w.L_v2, w.L_ham_v1 - w.L_ham_v2
t = w[w.yontem == "tam"][["cift_id", "konum", "ayrim", "ayrim_ham"]].rename(columns={"ayrim": "ayrim_tam", "ayrim_ham": "ayrim_ham_tam"})
w = w.merge(t, on=["cift_id", "konum"])
w = w[w.ayrim_tam >= ESIK_AYRIM].copy()                                       # K3 (2), eski ölçüyle: çift kümesi aynı
w["kayip"] = 1 - w.ayrim / w.ayrim_tam
w["kayip_ham"] = 1 - w.ayrim_ham / w.ayrim_ham_tam
w["mutlak_ham"] = w.ayrim_ham_tam - w.ayrim_ham

# --- 1. Tam önbellekte modelin gerçek güveni
tv = w[w.yontem == "tam"]
print("\n=== Tam önbellek, çift-konum başına ayrım (medyan [çeyrekler])")
for g, x in tv.groupby("grup"):
    q = x.ayrim_ham_tam.quantile([0.25, 0.5, 0.75]).round(1).tolist()
    print(f"{g:11s} n={len(x):3d}  eski ölçü medyan {x.ayrim_tam.median():5.1f} (tavanda %{100 * (x.ayrim_tam >= TAVAN).mean():.0f})"
          f"  |  yuvarlanmamış medyan {q[1]} [{q[0]}; {q[2]}]")


# --- 2. H-A1 / H-A2, üst bütçe, üç ölçü
def boot_fark(a, b, col, rng):
    ka = [v[col].to_numpy() for _, v in a.groupby("sablon_id")]
    kb = [v[col].to_numpy() for _, v in b.groupby("sablon_id")]
    out = [np.median(np.concatenate([ka[i] for i in rng.integers(0, len(ka), len(ka))])) -
           np.median(np.concatenate([kb[i] for i in rng.integers(0, len(kb), len(kb))])) for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


def karsilastir(baslik, col):
    rng = np.random.default_rng(TOHUM)
    sat = []
    for y in YONTEMLER:
        c = w[(w.yontem == y) & w.butce.between(*UST)].groupby(["cift_id", "grup", "sablon_id"])[col].mean().reset_index()
        for kod, g1 in [("H-A1 hal>kök", "hal"), ("H-A2 olumsuzluk>kök", "olumsuzluk")]:
            a, b = c[c.grup == g1], c[c.grup == "kok"]
            ga = boot_fark(a, b, col, rng)
            sa, sb = a.groupby("sablon_id")[col].mean(), b.groupby("sablon_id")[col].mean()
            sat.append(dict(hipotez=kod, yontem=y, n_cift=f"{len(a)}/{len(b)}", n_sablon=f"{len(sa)}/{len(sb)}",
                            medyan_1=a[col].median(), medyan_kok=b[col].median(), fark=a[col].median() - b[col].median(),
                            ga_alt=ga[0], ga_ust=ga[1],
                            p_cift=mannwhitneyu(a[col], b[col], alternative="greater").pvalue,
                            p_sablon=mannwhitneyu(sa, sb, alternative="greater").pvalue))
    print(f"\n=== {baslik}")
    print(pd.DataFrame(sat).round(3).to_string(index=False, formatters={"p_cift": "{:.2g}".format, "p_sablon": "{:.2g}".format}))


karsilastir("Eski ölçü: ayrım kaybı (test_analiz.py ile aynı yön ve büyüklükte olmalı)", "kayip")
karsilastir("Yuvarlanmamış: göreli ayrım kaybı, 1 − ayrım / ayrım_tam", "kayip_ham")
karsilastir("Yuvarlanmamış: mutlak ayrım kaybı, ayrım_tam − ayrım (log birimi)", "mutlak_ham")

# --- 3. Kökün eski ölçüde görünmeyen kaybı: tam önbellekte tavandaki kök bağlamları sıkıştırınca ne kaybediyor?
print("\n=== Eski ölçüde tavanda kalan bağlamlar (üst bütçe, sıkıştırmadan sonra da ayrım >= 18,3)")
for y in YONTEMLER:
    x = w[(w.yontem == y) & w.butce.between(*UST) & (w.ayrim >= TAVAN)]
    for g, s in x.groupby("grup"):
        print(f"{y:9s} {g:11s} satır {len(s):4d}  eski kayıp medyan {s.kayip.median():.3f}  |  yuvarlanmamış kayıp medyan "
              f"{s.kayip_ham.median():.3f} (sıfırdan büyük olan %{100 * (s.kayip_ham > 0).mean():.0f})")
print("(Eski ölçüde bu satırların kaybı tam 0 görünüyordu; yuvarlanmamış kayıp > 0 ise kökün gizli kaybı bu.)")
