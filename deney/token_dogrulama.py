"""Token düzeyi ön kayıtlı testler (notlar/token_onkayit.md). Keşif ve doğrulama setinde aynı kod çalışır.

Örnek:
    python deney/token_dogrulama.py --klasor sonuclar/token_kayit --ozellik sonuclar/token_ozellik.csv.gz
    python deney/token_dogrulama.py --klasor sonuclar/token_kayit_dogrulama --ozellik sonuclar/token_ozellik_dogrulama.csv.gz
"""

import argparse
import glob

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# (ad, tutulma sütunu, grup sütunu): grup 1 = odak, 0 = karşılaştırma. Beklenen yön: odak daha az tutulur.
HIPOTEZLER = [
    ("H-T1", "knorm_4096", "ek_var"),
    ("H-T2", "snapkv_4096", "olumsuzluk_eki"),
    ("H-T3", "expected_4096", "olumsuzluk_eki"),
    ("H-T4", "expected_4096", "ayrilma"),
    ("H-T5", "snapkv_4096", "ayrilma"),
]


def veri(klasor, ozellik):
    t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{klasor}/*.csv.gz"))], ignore_index=True)
    o = pd.read_csv(ozellik, low_memory=False)
    d = t.merge(o, on=["belge_id", "belge_poz"])
    d = d[(d["pencere"] == 0) & (d["tur"] == "kelime") & (d["n_analiz"] > 0)].copy()
    d["sira"] = d["kelime_ici_sira"].clip(upper=3)
    hal = d["hal_eki"] == 1
    # ayrılma (-den) = 1, yönelme (-e) = 0, diğerleri dışarıda
    d["ayrilma"] = np.where(hal & (d["kelime_hal"] == "ayrılma"), 1.0,
                            np.where(hal & (d["kelime_hal"] == "yönelme"), 0.0, np.nan))
    return d


def belge_farki(d, sutun, grup):
    """Belge başına: kelime içi sıra tabakalarında (odak − karşılaştırma), odak token sayısıyla ağırlıklı ortalama."""
    x = d[d[grup].notna()]
    sonuc = {}
    for belge, db in x.groupby("belge_id"):
        m = db.groupby(["sira", grup])[sutun].agg(["mean", "count"]).unstack(grup).dropna()
        if m.empty:
            continue
        fark = m[("mean", 1.0)] - m[("mean", 0.0)]
        w = m[("count", 1.0)]
        sonuc[belge] = (fark * w).sum() / w.sum()
    return pd.Series(sonuc)


def holm(p):
    p = np.asarray(p)
    sira = np.argsort(p)
    duz = np.empty_like(p)
    onceki = 0
    for k, i in enumerate(sira):
        onceki = max(onceki, min(1, (len(p) - k) * p[i]))
        duz[i] = onceki
    return duz


def testler(d, hipotezler=HIPOTEZLER, seed=0):
    rng = np.random.default_rng(seed)
    satirlar = []
    for ad, sutun, grup in hipotezler:
        f = belge_farki(d, sutun, grup)
        bs = [rng.choice(f.values, len(f)).mean() for _ in range(2000)]
        satirlar.append({
            "hipotez": ad, "tutulma": sutun, "grup": grup, "n_belge": len(f),
            "odak_token": int((d[grup] == 1).sum()), "ort_fark": round(f.mean(), 4),
            "ga_alt": round(np.percentile(bs, 2.5), 4), "ga_ust": round(np.percentile(bs, 97.5), 4),
            "eksi_belge": int((f < 0).sum()), "p": wilcoxon(f, alternative="less").pvalue,
        })
    s = pd.DataFrame(satirlar)
    s["p_holm"] = holm(s["p"].values)
    s["karar"] = np.where((s["p_holm"] < 0.05) & (s["ort_fark"] < 0), "doğrulandı",
                          np.where(s["ort_fark"] < 0, "zayıf (yön aynı)", "doğrulanmadı (ters yön)"))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klasor", default="sonuclar/token_kayit")
    ap.add_argument("--ozellik", default="sonuclar/token_ozellik.csv.gz")
    args = ap.parse_args()
    s = testler(veri(args.klasor, args.ozellik))
    with pd.option_context("display.width", 200):
        print(s.to_string(index=False, formatters={"p": "{:.2g}".format, "p_holm": "{:.2g}".format}))


if __name__ == "__main__":
    main()
