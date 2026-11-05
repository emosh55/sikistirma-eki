# Koruma kuralları analizi (KEŞİF, ön kayıtlı değil). Eğitim + geliştirme verisi.
# Çalıştır:  python analiz/koruma_analiz.py sonuclar/koruma_kesif.csv
# Ön işleme test_analiz.py'nin kendisiyle (iğnesiz eleme, K3, kayıp, eğilim); çıktısı gizli.
import contextlib
import io
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DOSYA = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/koruma_kesif.csv"
YOL = "analiz/test_analiz.py"
KAYNAK = open(YOL, encoding="utf-8").read()
DUY = 'hipotezler(aralik_A3=ALT, kosul=lambda x: x.ayrim_tam >= 15, baslik="Duyarlılık: yalnız tam önbellekte ayrım >= 15 (betimsel, Holm dışı)")'
KAYNAK = KAYNAK.replace(DUY, f"try:\n    {DUY}\nexcept ValueError:\n    pass")
eski, g = sys.argv, {"__name__": "test_analiz"}
sys.argv = [YOL, DOSYA]
with contextlib.redirect_stdout(io.StringIO()) as t:
    exec(compile(KAYNAK, YOL, "exec"), g)
sys.argv = eski
r = t.getvalue()
print(r[:r.index("=== Hipotez")].strip())
cift_ozet, YONTEMLER = g["cift_ozet"], g["YONTEMLER"]
butceler = sorted(b for b in g["w"].butce.unique() if b)
KURALLAR = sorted({y.split("~")[1] for y in g["w"].yontem.unique() if "~" in y})

print("\n=== Grup medyanı kayıp / eğilim kayması (çift başına), bütçe bazında")
for b in butceler:
    tablo = []
    for y in YONTEMLER:
        for kural in [""] + ["~" + k for k in KURALLAR]:
            m = cift_ozet(y + kural, (b, b)).groupby("grup")[["kayip", "d_egilim"]].median()
            tablo.append(pd.Series({gr: f"{v.kayip:.2f} / {v.d_egilim:+.2f}" for gr, v in m.iterrows()}, name=f"{y}{kural}"))
    print(f"\nbütçe {b}"); print(pd.DataFrame(tablo).to_string())

print("\n=== Eşli karşılaştırma: kayıp(taban) − kayıp(kural), bütün bütçeler (keşif, düzeltmesiz)")
sat = []
for y in YONTEMLER:
    taban = cift_ozet(y, (min(butceler), max(butceler))).set_index("cift_id")
    for kural in ["~" + k for k in KURALLAR]:
        k = cift_ozet(y + kural, (min(butceler), max(butceler))).set_index("cift_id")
        for grup in ["hal", "kok", "olumsuzluk"]:
            ix = taban[taban.grup == grup].index.intersection(k.index)
            f = taban.loc[ix, "kayip"] - k.loc[ix, "kayip"]
            e = k.loc[ix, "d_egilim"] - taban.loc[ix, "d_egilim"]
            sat.append(dict(yontem=y, kural=kural[1:], grup=grup, n=len(ix), kayip_azalma=f.median(),
                            p=wilcoxon(f).pvalue if len(ix) > 5 and f.abs().sum() else np.nan,
                            egilim_degisim=e.median()))
print(pd.DataFrame(sat).round(3).to_string(index=False, formatters={"p": "{:.2g}".format}))
print("kayip_azalma > 0: kural kaybı azaltıyor. egilim_degisim olumsuzlukta > 0: 'olumsuz'a kayma azalıyor.")
