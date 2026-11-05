# H6 koruma kuralı test analizi (notlar/ana_deney_kayit_koruma.md). Kilitle birlikte donar.
# Çalıştır (repo kökünden):  python analiz/koruma_test_analiz.py sonuclar/koruma_test.csv
# Ön işleme (iğnesiz eleme, K3, kayıp, eğilim) test_analiz.py'nin kendisiyle yapılır (aynı kod, çıktısı gizli).
import contextlib
import io
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DOSYA = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/koruma_test.csv"
YOL = "analiz/test_analiz.py"
B, TOHUM = 2000, 0
TUM = (2048, 7168)
KURAL, EK = "~ekli_fiil", ["~ekli"]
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


def ozet(yontem, aralik, grup):
    c = cift_ozet(yontem, aralik)
    return c[c.grup == grup].set_index("cift_id")


def boot(fark, sablon, rng):
    kume = [v.to_numpy() for _, v in fark.groupby(sablon)]
    out = [np.median(np.concatenate([kume[i] for i in rng.integers(0, len(kume), len(kume))])) for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


def esli(a, b, aralik, grup, col):
    A, Bq = ozet(a, aralik, grup), ozet(b, aralik, grup)
    ortak = A.index.intersection(Bq.index)
    return A.loc[ortak, col] - Bq.loc[ortak, col], A.loc[ortak, "sablon_id"]


rng = np.random.default_rng(TOHUM)
sat = []
for y in YONTEMLER:
    fark, sablon = esli(y, y + KURAL, TUM, "hal", "kayip")             # taban − kural > 0
    ga = boot(fark, sablon, rng)
    sat.append(dict(hipotez="H6", yontem=y, n=len(fark), etki=fark.median(), ga_alt=ga[0], ga_ust=ga[1],
                    p=wilcoxon(fark, alternative="greater").pvalue, az=len(fark) < EN_AZ))
r = pd.DataFrame(sat)
sira = r.p.sort_values().index
r["p_holm"] = (r.p[sira] * np.arange(len(r), 0, -1)).cummax().clip(upper=1).reindex(r.index)
r["karar"] = np.where(r.az, "betimsel (n<30)", np.where(r.etki <= 0, "doğrulanmadı",
                                                       np.where(r.p_holm < 0.05, "doğrulandı", "zayıf")))
print(f"\n=== H6 (Holm {len(r)} test): kayıp(taban) − kayıp({KURAL[1:]}), hal eki, bütün bütçeler")
print(r.drop(columns="az").round(3).to_string(index=False, formatters={"p": "{:.2g}".format, "p_holm": "{:.2g}".format}))

print("\n=== Betimsel eşli farklar (Holm dışı, iki yönlü p)")
sat = []
for y in YONTEMLER:
    for kural in [KURAL] + EK:
        for grup, aralik, col, ad in [("hal", TUM, "kayip", "kayıp azalması, tüm"), ("kok", TUM, "kayip", "kayıp azalması, tüm"),
                                      ("olumsuzluk", TUM, "kayip", "kayıp azalması, tüm"),
                                      ("olumsuzluk", ALT, "d_egilim", "eğilim(kural) − eğilim(taban), alt")]:
            if col == "kayip":
                f, _ = esli(y, y + kural, aralik, grup, col)
            else:
                f, _ = esli(y + kural, y, aralik, grup, col)
            sat.append(dict(yontem=y, kural=kural[1:], grup=grup, olcu=ad, n=len(f), medyan=f.median(),
                            p=wilcoxon(f).pvalue if len(f) > 5 and f.abs().sum() else np.nan))
print(pd.DataFrame(sat).round(3).to_string(index=False, formatters={"p": "{:.2g}".format}))
print("kayıp azalması > 0: kural kaybı azaltıyor. Olumsuzlukta eğilim farkı > 0: 'olumsuz'a kayma azalıyor.")

print("\n=== Betimsel: grup medyanı kayıp / eğilim kayması (çift başına; tüm = 2048–7168, alt = 2048–4096)")
tablo = []
for y in YONTEMLER:
    for tur in ["", KURAL] + EK:
        for ad, ar in [("tüm", TUM), ("alt", ALT)]:
            m = cift_ozet(y + tur, ar).groupby("grup")[["kayip", "d_egilim"]].median()
            tablo.append(pd.Series({gr: f"{v.kayip:.2f} / {v.d_egilim:+.2f}" for gr, v in m.iterrows()}, name=f"{y}{tur} {ad}"))
print(pd.DataFrame(tablo).to_string())
