# test_analiz.py ile aynı; tek fark: duyarlılık (ayrım>=15) satırı atlanır, Llama verisinde boş grup çökertiyor (ek ön kayıt Sapma 4).
# Ön kayıtlı test analizi (notlar/ana_deney_kayit.md §5–6). Kilitle birlikte donar; sonradan değişirse Sapmalar'a yazılır.
# Çalıştır (repo kökünden):  python analiz/test_analiz.py sonuclar/test.csv
# Kuru koşu verisiyle deneme: python analiz/test_analiz.py sonuclar/kuru_kosu.csv
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

DOSYA = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/test.csv"
E = 1e-4                  # olasılıklara eklenen küçük sayı
ESIK_AYRIM = 4.4          # K3 ayırt etme şartı
ESIK_IGNESIZ = 0.9        # iğnesiz koşulda iki seçenekten biri bu olasılığı aşarsa çift çıkar
EN_AZ_CIFT = 30           # bir grupta bundan az çift kalırsa grup yalnız betimsel
UST, ALT = (5120, 7168), (2048, 4096)
YONTEMLER = ["snapkv", "expected"]
B, TOHUM = 2000, 0

d = pd.read_csv(DOSYA, low_memory=False)
d["grup"] = np.select([d.ek_turu == "e/den", d.kategori == "olumsuzluk", d.kategori == "kok", d.kategori == "yokluk_eki"],
                      ["hal", "olumsuzluk", "kok", "yokluk"], "hal_yakin")
d["butce"] = d.butce.fillna(0)

# --- İğnesiz eleme: model iğne olmadan iki seçenekten birini > 0,9 seçiyorsa çift çıkar
ig = d[d.yontem == "ignesiz"]
ignesiz_cikan = set(ig[ig[["p_dogru", "p_karsi"]].max(axis=1) > ESIK_IGNESIZ].cift_id)
d = d[(d.yontem != "ignesiz") & ~d.cift_id.isin(ignesiz_cikan)].copy()

# --- L, ayrım, eğilim
ps0 = np.where(d.surum == "v1", d.p_dogru, d.p_karsi)
ps1 = np.where(d.surum == "v1", d.p_karsi, d.p_dogru)
d["L"] = np.log((ps0 + E) / (ps1 + E))
d["karar"] = np.where(d[["p_dogru", "p_karsi", "p_yok"]].max(axis=1) < 0.5, "kararsiz", d.cevap)

# K3 (1): tam önbellekte cevap türü "doğru" olmayan bağlam çıkar (§4: en yüksek olasılık 0,5 altındaysa kararsız; ana_deney_kayit.md Sapma 1)
tam = d[d.yontem == "tam"]
ok = tam[(tam.cevap == "dogru") & (tam[["p_dogru", "p_karsi", "p_yok"]].max(axis=1) >= 0.5)][["cift_id", "surum", "konum"]]
n_baglam0, d = d.groupby(["cift_id", "surum", "konum"]).ngroups, d.merge(ok, on=["cift_id", "surum", "konum"])

w = d.pivot_table(index=["cift_id", "grup", "sablon_id", "konum", "yontem", "butce"], columns="surum", values="L").dropna().reset_index()
w["ayrim"], w["egilim"] = w.v1 - w.v2, (w.v1 + w.v2) / 2
t = w[w.yontem == "tam"][["cift_id", "konum", "ayrim", "egilim"]].rename(columns={"ayrim": "ayrim_tam", "egilim": "egilim_tam"})
w = w.merge(t, on=["cift_id", "konum"])
# K3 (2): tam önbellekte ayrım < 4,4 olan çift-konum çıkar
w = w[w.ayrim_tam >= ESIK_AYRIM].copy()
w["kayip"] = 1 - w.ayrim / w.ayrim_tam
w["d_egilim"] = w.egilim - w.egilim_tam

# --- Eleme raporu
tum = pd.read_csv(DOSYA, low_memory=False, usecols=["cift_id", "kategori", "ek_turu", "sablon_id"]).drop_duplicates("cift_id")
tum["grup"] = np.select([tum.ek_turu == "e/den", tum.kategori == "olumsuzluk", tum.kategori == "kok", tum.kategori == "yokluk_eki"],
                        ["hal", "olumsuzluk", "kok", "yokluk"], "hal_yakin")
kalan = w[w.yontem == "tam"].groupby("grup").agg(cift=("cift_id", "nunique"), sablon=("sablon_id", "nunique"))
rapor = pd.DataFrame({"cift_bas": tum.groupby("grup").cift_id.nunique(), "sablon_bas": tum.groupby("grup").sablon_id.nunique()})
rapor = rapor.join(kalan).fillna(0).astype(int)
rapor["ignesiz_cikan"] = tum[tum.cift_id.isin(ignesiz_cikan)].groupby("grup").size().reindex(rapor.index).fillna(0).astype(int)
print(f"=== {DOSYA}\nEleme (iğnesiz + K3; kalan = en az bir konumda):")
print(rapor.to_string())
yeterli = {g: rapor.loc[g, "cift"] >= EN_AZ_CIFT if g in rapor.index else False for g in ["hal", "olumsuzluk", "kok"]}
for g, y in yeterli.items():
    if not y:
        print(f"UYARI: {g} grubunda {EN_AZ_CIFT}'dan az çift: bu grubu içeren hipotez yalnız betimsel.")


def cift_ozet(yontem, aralik, kosul=None):
    x = w[(w.yontem == yontem) & w.butce.between(*aralik)]
    if kosul is not None:
        x = x[kosul(x)]
    return x.groupby(["cift_id", "grup", "sablon_id"])[["kayip", "d_egilim"]].mean().reset_index()


def kume_boot(f, gruplar, col, rng):
    """Şablon düzeyinde küme bootstrap: her grup içinde şablonlar yerine koyarak çekilir; f grupların değer dizilerini alır."""
    kumeler = [[v[col].to_numpy() for _, v in g.groupby("sablon_id")] for g in gruplar]
    out = []
    for _ in range(B):
        parca = [np.concatenate([k[i] for i in rng.integers(0, len(k), len(k))]) for k in kumeler]
        out.append(f(*parca))
    return np.percentile(out, [2.5, 97.5])


def hipotezler(aralik_A3=UST, kosul=None, baslik=""):
    rng = np.random.default_rng(TOHUM)
    sat = []
    for y in YONTEMLER:
        c = cift_ozet(y, UST, kosul)
        c3 = cift_ozet(y, aralik_A3, kosul)
        h, k, o = c[c.grup == "hal"], c[c.grup == "kok"], c[c.grup == "olumsuzluk"]
        o3 = c3[c3.grup == "olumsuzluk"]
        for kod, a, b, col, alt in [("H-A1", h, k, "kayip", "greater"), ("H-A2", o, k, "kayip", "greater")]:
            p = mannwhitneyu(a[col], b[col], alternative=alt).pvalue
            fark = a[col].median() - b[col].median()
            ga = kume_boot(lambda u, v: np.median(u) - np.median(v), [a, b], col, rng)
            sat.append(dict(hipotez=kod, yontem=y, n=f"{len(a)}/{len(b)}", etki=fark, ga_alt=ga[0], ga_ust=ga[1], p=p, yon_dogru=fark > 0))
        for kod, a, alt in [("H-A3", o3, "less"), ("H-A4", h, "greater")]:
            p = wilcoxon(a.d_egilim, alternative=alt).pvalue
            m = a.d_egilim.median()
            ga = kume_boot(np.median, [a], "d_egilim", rng)
            sat.append(dict(hipotez=kod, yontem=y, n=str(len(a)), etki=m, ga_alt=ga[0], ga_ust=ga[1], p=p,
                            yon_dogru=(m < 0) if alt == "less" else (m > 0)))
    r = pd.DataFrame(sat)
    # Holm (8 test)
    sira = r.p.sort_values().index
    m = len(r)
    holm, onceki = pd.Series(index=r.index, dtype=float), 0.0
    for i, ix in enumerate(sira):
        onceki = max(onceki, min(1.0, (m - i) * r.loc[ix, "p"]))
        holm[ix] = onceki
    r["p_holm"] = holm
    r["karar"] = np.where(~r.yon_dogru, "doğrulanmadı", np.where(r.p_holm < 0.05, "doğrulandı", "zayıf"))
    gecersiz = [g for g, v in yeterli.items() if not v]
    if kosul is not None:  # alt kümede 30 çift şartı yeniden uygulanır (ana_deney_kayit.md Sapma 1)
        tt = w[w.yontem == "tam"]
        say = tt[kosul(tt)].groupby("grup").cift_id.nunique()
        gecersiz = sorted(set(gecersiz) | {g for g in ["hal", "olumsuzluk", "kok"] if say.get(g, 0) < EN_AZ_CIFT})
    for g, kodlar in {"hal": ["H-A1", "H-A4"], "olumsuzluk": ["H-A2", "H-A3"], "kok": ["H-A1", "H-A2"]}.items():
        if g in gecersiz:
            r.loc[r.hipotez.isin(kodlar), "karar"] = "betimsel (n<30)"
    print(f"\n=== {baslik}")
    print(r.round({"etki": 3, "ga_alt": 3, "ga_ust": 3}).to_string(index=False, formatters={"p": "{:.2g}".format, "p_holm": "{:.2g}".format}))
    return r


ana = hipotezler(aralik_A3=ALT, baslik="Hipotez testleri (birincil, Holm 8 test; H-A3 alt bütçe)")
print("\n=== Duyarlılık (ayrım>=15): Llama verisinde boş grup, atlandı")

# --- İkincil, betimsel
print("\n=== Cevap türleri, üst bütçe")
for y in YONTEMLER:
    x = d[(d.yontem == y) & d.butce.between(*UST)]
    print(y); print(pd.crosstab(x.grup, x.karar, normalize="index").round(3).to_string())
    kk = x[x.karar == "karsi"]
    print("karşı üreten benzersiz çift / şablon:", kk.groupby("grup").agg(cift=("cift_id", "nunique"), sablon=("sablon_id", "nunique")).to_dict())
print("\n=== Grup medyanları (çift başına): ayrım kaybı / eğilim kayması")
tablo = []
for y in YONTEMLER + ["knorm"]:
    for ad, ar in [("üst", UST), ("alt", ALT)]:
        m = cift_ozet(y, ar).groupby("grup")[["kayip", "d_egilim"]].median()
        tablo.append(pd.Series({g: f"{r.kayip:.2f} / {r.d_egilim:+.2f}" for g, r in m.iterrows()}, name=f"{y} {ad}"))
print(pd.DataFrame(tablo).to_string())
s = d[d.yontem == "streaming"]
if len(s):
    print("\nStreamingLLM son konum doğru oranı:", round((s.cevap == "dogru").mean(), 3))
k = d[d.yontem == "knorm"]
if len(k):
    print("Knorm kararsız oranı:", round((k.karar == "kararsiz").mean(), 3))
