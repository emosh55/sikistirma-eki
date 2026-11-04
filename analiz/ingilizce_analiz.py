# İngilizce ek ön kaydının analizi (notlar/ana_deney_kayit_ingilizce.md). Kilitle birlikte donar.
# Çalıştır (repo kökünden):  python analiz/ingilizce_analiz.py sonuclar/ingilizce_test.csv sonuclar/test.csv
# 1) İngilizce veride ana analiz (test_analiz.py, aynen): H-A1–H-A4, Holm 8.
# 2) H-E1 (dil karşılaştırması, fark içinde fark): aynı çiftlerde kayıp(TR) − kayıp(EN), hal grubunda kök grubundan
#    farklı mı? Üst bütçe, SnapKV ve ExpectedAttention, iki yönlü Mann-Whitney, Holm 2 test.
import contextlib
import io
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

EN = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/ingilizce_test.csv"
TR = sys.argv[2] if len(sys.argv) > 2 else "sonuclar/test.csv"
YOL = "analiz/test_analiz.py"
B, TOHUM = 2000, 0


DUYARLILIK = 'hipotezler(aralik_A3=ALT, kosul=lambda x: x.ayrim_tam >= 15, baslik="Duyarlılık: yalnız tam önbellekte ayrım >= 15 (betimsel, Holm dışı)")'
KAYNAK = open(YOL, encoding="utf-8").read()
assert KAYNAK.count(DUYARLILIK) == 1
# Tek fark: duyarlılık bölümü boş grupta çökerse (Llama'da oldu) atlanır; geri kalan aynen çalışır.
KAYNAK = KAYNAK.replace(DUYARLILIK, f"try:\n    {DUYARLILIK}\nexcept ValueError as e:\n    print('\\n=== Duyarlılık atlandı (boş grup):', e)")


def calistir(dosya, sessiz):
    eski, g = sys.argv, {"__name__": "test_analiz"}
    sys.argv = [YOL, dosya]
    try:
        with contextlib.redirect_stdout(io.StringIO()) if sessiz else contextlib.nullcontext():
            exec(compile(KAYNAK, YOL, "exec"), g)
    finally:
        sys.argv = eski
    return g


print("########## 1) İngilizce: ana analiz (test_analiz.py)")
g_en = calistir(EN, sessiz=False)
g_tr = calistir(TR, sessiz=True)
UST, yontemler = g_en["UST"], g_en["YONTEMLER"]

print("\n########## 2) H-E1: kayıp(TR) − kayıp(EN), hal ile kök karşılaştırması (üst bütçe)")
rng = np.random.default_rng(TOHUM)
sat = []
for y in yontemler:
    tr = g_tr["cift_ozet"](y, UST)[["cift_id", "grup", "sablon_id", "kayip"]]
    en = g_en["cift_ozet"](y, UST)[["cift_id", "kayip"]]
    c = tr.merge(en, on="cift_id", suffixes=("_tr", "_en"))   # iki dilde de K3'ten geçen çiftler
    c["fark"] = c.kayip_tr - c.kayip_en
    h, k = c[c.grup == "hal"], c[c.grup == "kok"]
    p = mannwhitneyu(h.fark, k.fark, alternative="two-sided").pvalue
    etki = h.fark.median() - k.fark.median()
    kume = [[v.fark.to_numpy() for _, v in g.groupby("sablon_id")] for g in (h, k)]
    boot = []
    for _ in range(B):
        u, v = (np.concatenate([q[i] for i in rng.integers(0, len(q), len(q))]) for q in kume)
        boot.append(np.median(u) - np.median(v))
    ga = np.percentile(boot, [2.5, 97.5])
    sat.append(dict(hipotez="H-E1", yontem=y, n=f"{len(h)}/{len(k)}", hal_tr=h.kayip_tr.median(), hal_en=h.kayip_en.median(),
                    kok_tr=k.kayip_tr.median(), kok_en=k.kayip_en.median(), etki=etki, ga_alt=ga[0], ga_ust=ga[1], p=p,
                    az=min(len(h), len(k)) < g_en["EN_AZ_CIFT"]))
r = pd.DataFrame(sat)
sira = r.p.sort_values().index                     # Holm, 2 test
holm = (r.p[sira] * np.arange(len(r), 0, -1)).cummax().clip(upper=1)
r["p_holm"] = holm.reindex(r.index)
r["karar"] = np.where(r.az, "betimsel (n<30)",
                      np.where(r.p_holm < 0.05, np.where(r.etki > 0, "TR'de ek daha çok kayboluyor", "EN'de kelime daha çok kayboluyor"),
                               "fark yok"))
print(r.drop(columns="az").round(3).to_string(index=False, formatters={"p": "{:.2g}".format, "p_holm": "{:.2g}".format}))
print("(etki > 0: hal ekinin Türkçedeki fazladan kaybı, İngilizcedeki edatın fazladan kaybından büyük; kök iki dilde kontrol)")
