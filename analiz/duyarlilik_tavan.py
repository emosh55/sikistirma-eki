# Duyarlılık analizi (KEŞİF, ön kayıt dışı; 5 Kasım). Ön kayıtlı test analizine (analiz/test_analiz.py) dokunmaz.
# Üç soru:
#   1. Tavan: `ayrim` 18,42'de tavana dayanıyor (olasılıklar 4 basamak + E = 1e-4). Tavana dayanmayan ölçülerle
#      H-A1/H-A2/H-A3 aynı sonucu veriyor mu?  (a) doğru cevabın olasılığındaki düşüş, (b) tavandaki bağlamlar dışarıda.
#   2. Kümelenme: aynı şablondan gelen çiftler bağımsız değil. Şablon ortalamalarıyla test.
#   3. Token sayısı: kök çiftlerinde ayırt edici token sayısı (fark_tok) halden fazla. Bunu sabitleyince hal > kök kalıyor mu?
# Eleme ön kayıtla aynı (iğnesiz + K3), yani çift kümesi aynı.
# Çalıştır: python analiz/duyarlilik_tavan.py sonuclar/test.csv > sonuclar/duyarlilik_tavan.txt
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, wilcoxon

DOSYA = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/test.csv"
E, ESIK_AYRIM, ESIK_IGNESIZ, TAVAN = 1e-4, 4.4, 0.9, 18.3
UST, ALT = (5120, 7168), (2048, 4096)
YONTEMLER = ["snapkv", "expected"]
B, TOHUM = 2000, 0

d = pd.read_csv(DOSYA, low_memory=False)
d["grup"] = np.select([d.ek_turu == "e/den", d.kategori == "olumsuzluk", d.kategori == "kok", d.kategori == "yokluk_eki"],
                      ["hal", "olumsuzluk", "kok", "yokluk"], "hal_yakin")
d["butce"] = d.butce.fillna(0)
ig = d[d.yontem == "ignesiz"]
cikan = set(ig[ig[["p_dogru", "p_karsi"]].max(axis=1) > ESIK_IGNESIZ].cift_id)
d = d[(d.yontem != "ignesiz") & ~d.cift_id.isin(cikan)].copy()
ps0 = np.where(d.surum == "v1", d.p_dogru, d.p_karsi)
ps1 = np.where(d.surum == "v1", d.p_karsi, d.p_dogru)
d["L"] = np.log((ps0 + E) / (ps1 + E))
d["p_olumsuz"] = ps1                      # olumsuzlukta s1 hep olumsuz seçenek
d["fark_tok"] = pd.to_numeric(d.fark_tok, errors="coerce")
tam = d[d.yontem == "tam"]
ok = tam[(tam.cevap == "dogru") & (tam[["p_dogru", "p_karsi", "p_yok"]].max(axis=1) >= 0.5)][["cift_id", "surum", "konum"]]
d = d.merge(ok, on=["cift_id", "surum", "konum"])

# bağlam düzeyinde tam önbellek değerleri
tb = d[d.yontem == "tam"][["cift_id", "surum", "konum", "p_dogru", "p_olumsuz"]].rename(
    columns={"p_dogru": "p_dogru_tam", "p_olumsuz": "p_olumsuz_tam"})
d = d.merge(tb, on=["cift_id", "surum", "konum"])
d["dusus"] = d.p_dogru_tam - d.p_dogru
d["olumsuza"] = d.p_olumsuz - d.p_olumsuz_tam

# K3 (2) ve ayrım (ön kayıtla aynı)
w = d.pivot_table(index=["cift_id", "konum", "yontem", "butce"], columns="surum", values="L").dropna().reset_index()
w["ayrim"] = w.v1 - w.v2
t = w[w.yontem == "tam"][["cift_id", "konum", "ayrim"]].rename(columns={"ayrim": "ayrim_tam"})
w = w.merge(t, on=["cift_id", "konum"])
w = w[w.ayrim_tam >= ESIK_AYRIM].copy()
w["kayip"] = 1 - w.ayrim / w.ayrim_tam
d = d.merge(w[["cift_id", "konum", "yontem", "butce", "ayrim", "ayrim_tam", "kayip"]],
            on=["cift_id", "konum", "yontem", "butce"])
bilgi = d.drop_duplicates("cift_id").set_index("cift_id")[["grup", "sablon_id"]]
bilgi["fark_tok"] = d.groupby("cift_id").fark_tok.mean()      # iki sürümün ortalaması


def cift(y, aralik, kosul=None):
    x = d[(d.yontem == y) & d.butce.between(*aralik)]
    if kosul is not None:
        x = x[kosul(x)]
    return x.groupby("cift_id")[["dusus", "olumsuza", "kayip"]].mean().join(bilgi).reset_index()


def boot_fark(a, b, col, rng):
    ka = [v[col].to_numpy() for _, v in a.groupby("sablon_id")]
    kb = [v[col].to_numpy() for _, v in b.groupby("sablon_id")]
    out = [np.median(np.concatenate([ka[i] for i in rng.integers(0, len(ka), len(ka))])) -
           np.median(np.concatenate([kb[i] for i in rng.integers(0, len(kb), len(kb))])) for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


def karsilastir(baslik, col, kosul=None):
    rng = np.random.default_rng(TOHUM)
    sat = []
    for y in YONTEMLER:
        c = cift(y, UST, kosul)
        for kod, g1 in [("H-A1 hal>kök", "hal"), ("H-A2 olumsuzluk>kök", "olumsuzluk")]:
            a, b = c[c.grup == g1], c[c.grup == "kok"]
            ga = boot_fark(a, b, col, rng)
            sa, sb = a.groupby("sablon_id")[col].mean(), b.groupby("sablon_id")[col].mean()
            sat.append(dict(hipotez=kod, yontem=y, n_cift=f"{len(a)}/{len(b)}", n_sablon=f"{len(sa)}/{len(sb)}",
                            medyan_1=a[col].median(), medyan_kok=b[col].median(),
                            fark=a[col].median() - b[col].median(), ga_alt=ga[0], ga_ust=ga[1],
                            p_cift=mannwhitneyu(a[col], b[col], alternative="greater").pvalue,
                            p_sablon=mannwhitneyu(sa, sb, alternative="greater").pvalue))
    r = pd.DataFrame(sat)
    print(f"\n=== {baslik}")
    print(r.round(3).to_string(index=False, formatters={"p_cift": "{:.2g}".format, "p_sablon": "{:.2g}".format}))
    return r


print(f"=== {DOSYA} | çift sayısı (K3 sonrası):", bilgi.grup.value_counts().to_dict())
tv = d[d.yontem == "tam"].drop_duplicates(["cift_id", "konum"]).assign(tavan=lambda x: x.ayrim_tam >= TAVAN)
print("Tam önbellekte tavandaki çift-konum oranı:", tv.groupby(bilgi.grup.reindex(tv.cift_id).values).tavan.mean().round(3).to_dict())

# 1a. ön kayıtlı ölçü (karşılaştırma için)
karsilastir("Ön kayıtlı ölçü: ayrım kaybı, üst bütçe (test_analiz.py ile aynı olmalı)", "kayip")
# 1b. tavandaki bağlamlar dışarıda
karsilastir(f"Tavan dışı: yalnız tam önbellekte ayrım < {TAVAN} olan çift-konumlar, ayrım kaybı", "kayip",
            kosul=lambda x: x.ayrim_tam < TAVAN)
# 1c. tavansız ölçü: doğru cevabın olasılığındaki düşüş
karsilastir("Tavansız ölçü: doğru cevabın olasılığındaki düşüş (p_doğru_tam − p_doğru), üst bütçe", "dusus")

# H-A3 olasılıkla: olumsuz seçeneğe kayma, alt bütçe; sürümlere ayrı ayrı da bakılır
print("\n=== H-A3 olasılıkla (alt bütçe, olumsuzluk): olumsuz seçeneğin olasılığındaki artış")
sat = []
for y in YONTEMLER:
    x = d[(d.yontem == y) & d.butce.between(*ALT) & (d.grup == "olumsuzluk")]
    c = x.groupby("cift_id")[["olumsuza"]].mean().join(bilgi)
    s = c.groupby("sablon_id").olumsuza.mean()
    v = x.groupby("surum")[["dusus"]].mean().dusus
    sat.append(dict(yontem=y, n_cift=len(c), n_sablon=len(s), medyan=c.olumsuza.median(), ortalama=c.olumsuza.mean(),
                    p_cift=wilcoxon(c.olumsuza, alternative="greater").pvalue,
                    p_sablon=wilcoxon(s, alternative="greater").pvalue,
                    dusus_olumlu_surum=v.get("v1"), dusus_olumsuz_surum=v.get("v2")))
print(pd.DataFrame(sat).round(3).to_string(index=False, formatters={"p_cift": "{:.2g}".format, "p_sablon": "{:.2g}".format}))
print("(dusus_*: doğru cevabın olasılığındaki ortalama düşüş; olumlu sürüm daha çok düşüyorsa 'olumlu cümle daha kırılgan')")

# 3. Token sayısı: hal ve kök çiftleri, düşüş ~ grup + fark_tok, şablona göre kümelenmiş standart hata
print("\n=== Token sayısı sabitlenince: düşüş ~ hal + fark_tok (hal ve kök çiftleri, üst bütçe, şablon kümeli SH)")
print("fark_tok dağılımı:", bilgi[bilgi.grup.isin(["hal", "kok"])].groupby("grup").fark_tok.describe()[["mean", "min", "50%", "max"]].round(2).to_dict("index"))
for y in YONTEMLER:
    c = cift(y, UST)
    c = c[c.grup.isin(["hal", "kok"])].assign(hal=lambda x: (x.grup == "hal").astype(int))
    for col in ["dusus", "kayip"]:
        for f in [f"{col} ~ hal", f"{col} ~ hal + fark_tok"]:
            m = smf.ols(f, c).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(c.sablon_id)[0]})
            print(f"{y:9s} {f:24s} hal katsayısı {m.params['hal']:+.3f} [{m.conf_int().loc['hal', 0]:+.3f}, "
                  f"{m.conf_int().loc['hal', 1]:+.3f}] p {m.pvalues['hal']:.2g}"
                  + (f" | fark_tok {m.params['fark_tok']:+.3f} p {m.pvalues['fark_tok']:.2g}" if "fark_tok" in f else ""))
    ort = c[c.fark_tok.between(1.5, 2.5)]
    print(f"{y:9s} ortak bölge (fark_tok 1,5–2,5): hal {int((ort.grup == 'hal').sum())}, kök {int((ort.grup == 'kok').sum())} çift; "
          f"düşüş medyanı hal {ort[ort.grup == 'hal'].dusus.median():.3f}, kök {ort[ort.grup == 'kok'].dusus.median():.3f}")
