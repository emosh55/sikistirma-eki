# H5 geri yükleme analizi (notlar/ana_deney_kayit_geri.md). Kilitle birlikte donar.
# Çalıştır (repo kökünden):  python analiz/geri_analiz.py sonuclar/geri.csv
# Ön işleme (iğnesiz eleme, K3, L, ayrım, kayıp, eğilim) test_analiz.py'nin kendisiyle yapılır (aynı kod, çıktısı gizli).
import contextlib
import io
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DOSYA = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/geri.csv"
YOL = "analiz/test_analiz.py"
B, TOHUM = 2000, 0
TUM = (2048, 7168)
DUYARLILIK = 'hipotezler(aralik_A3=ALT, kosul=lambda x: x.ayrim_tam >= 15, baslik="Duyarlılık: yalnız tam önbellekte ayrım >= 15 (betimsel, Holm dışı)")'
KAYNAK = open(YOL, encoding="utf-8").read()
assert KAYNAK.count(DUYARLILIK) == 1
KAYNAK = KAYNAK.replace(DUYARLILIK, f"try:\n    {DUYARLILIK}\nexcept ValueError as e:\n    print('Duyarlılık atlandı (boş grup):', e)")

eski, g = sys.argv, {"__name__": "test_analiz"}
sys.argv = [YOL, DOSYA]
with contextlib.redirect_stdout(io.StringIO()) as tampon:
    exec(compile(KAYNAK, YOL, "exec"), g)
sys.argv = eski
rapor = tampon.getvalue()
print(rapor[:rapor.index("=== Hipotez")].strip())           # eleme tablosu
cift_ozet, ALT, YONTEMLER, EN_AZ = g["cift_ozet"], g["ALT"], g["YONTEMLER"], g["EN_AZ_CIFT"]
w = g["w"]


def ozet(yontem, aralik, grup):
    c = cift_ozet(yontem, aralik)
    return c[c.grup == grup].set_index("cift_id")


def boot(fark, sablon, rng):
    kume = [v.to_numpy() for _, v in fark.groupby(sablon)]
    out = [np.median(np.concatenate([kume[i] for i in rng.integers(0, len(kume), len(kume))])) for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


rng = np.random.default_rng(TOHUM)
sat = []
for y in YONTEMLER:
    for kod, grup, aralik, col, a, b in [
        ("H5-1", "hal", TUM, "kayip", y, f"{y}+fark"),                     # taban − fark > 0
        ("H5-2", "hal", TUM, "kayip", f"{y}+rastgele", f"{y}+fark"),       # rastgele − fark > 0
        ("H5-3", "olumsuzluk", ALT, "d_egilim", f"{y}+fark", y),          # fark − taban > 0 (olumsuza kayma azalır)
    ]:
        A, Bq = ozet(a, aralik, grup), ozet(b, aralik, grup)
        ortak = A.index.intersection(Bq.index)
        fark = A.loc[ortak, col] - Bq.loc[ortak, col]
        p = wilcoxon(fark, alternative="greater").pvalue
        ga = boot(fark, A.loc[ortak, "sablon_id"], rng)
        sat.append(dict(hipotez=kod, yontem=y, n=len(ortak), etki=fark.median(), ga_alt=ga[0], ga_ust=ga[1], p=p,
                        az=len(ortak) < EN_AZ))
r = pd.DataFrame(sat)
sira = r.p.sort_values().index
r["p_holm"] = (r.p[sira] * np.arange(len(r), 0, -1)).cummax().clip(upper=1).reindex(r.index)
r["karar"] = np.where(r.az, "betimsel (n<30)", np.where(r.etki <= 0, "doğrulanmadı",
                                                       np.where(r.p_holm < 0.05, "doğrulandı", "zayıf")))
print("\n=== H5 hipotezleri (Holm 6 test)")
print(r.drop(columns="az").round(3).to_string(index=False, formatters={"p": "{:.2g}".format, "p_holm": "{:.2g}".format}))
print("H5-1: taban kaybı − fark geri konunca kayıp; H5-2: rastgele − fark; H5-3: eğilim(fark) − eğilim(taban), alt bütçe")

print("\n=== Betimsel: grup medyanı kayıp / eğilim kayması (çift başına, bütün bütçeler; alt = 2048–4096)")
tablo = []
for y in YONTEMLER:
    for tur in ["", "+fark", "+rastgele", "+igne"]:
        for ad, ar in [("tüm", TUM), ("alt", ALT)]:
            m = cift_ozet(y + tur, ar).groupby("grup")[["kayip", "d_egilim"]].median()
            tablo.append(pd.Series({gr: f"{v.kayip:.2f} / {v.d_egilim:+.2f}" for gr, v in m.iterrows()}, name=f"{y}{tur} {ad}"))
print(pd.DataFrame(tablo).to_string())

print("\n=== Kontrol: tutulma oranları (fark geri konunca fark_tutulan 1 olmalı, kalan token tabanla aynı)")
d = g["d"]
k = d[d.yontem.str.contains(r"\+") | d.yontem.isin(YONTEMLER)]
print(k.groupby("yontem")[["fark_tutulan", "kelime_tutulan", "igne_tutulan"]].mean().round(3).to_string())
