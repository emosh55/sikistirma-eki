# H6 rastgele kelime kontrolü (KEŞİF, ön kayıt dışı; 24–25 Kasım). Bağımsız inceleme B8 / §25 "hâlâ açık".
# Soru: ekli_fiil kuralının kaybı azaltması "hangi kelimeler korunuyor"dan mı geliyor, yoksa aynı sayıda token'ı
# kapsayan herhangi bir kelime kümesini bütün tutmaktan mı? Kontrol: rastgele (aynı token sayısı, rastgele kelimeler)
# ve kelime (bütün kelimeler bütün tutulur). Ön işleme test_analiz.py'nin kendisiyle (koruma_test_analiz.py gibi).
# Çalıştır: python analiz/koruma_rastgele_analiz.py sonuclar/koruma_rastgele.csv sonuclar/koruma_test.csv
import contextlib
import io
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DOSYA = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/koruma_rastgele.csv"
ESKI = sys.argv[2] if len(sys.argv) > 2 else "sonuclar/koruma_test.csv"
YOL = "analiz/test_analiz.py"
B, TOHUM = 2000, 0
TUM = (2048, 7168)
ANAHTAR = ["cift_id", "surum", "konum", "yontem", "butce"]

# --- 0. Yeniden üretim: taban satırları H6 koşusuyla aynı mı? (kural satırları zeyrek yamasından sonra farklı olabilir, §28)
d = pd.read_csv(DOSYA, low_memory=False, usecols=ANAHTAR + ["p_dogru"])
e = pd.read_csv(ESKI, low_memory=False, usecols=ANAHTAR + ["p_dogru"])
for x in (d, e):
    x["butce"] = x.butce.fillna(0)
    x["konum"] = x.konum.fillna("")
    x["surum"] = x.surum.fillna("")
KURALLAR = [k for k in ["ekli_fiil", "rastgele", "kelime"] if d.yontem.str.endswith("~" + k).any()]
m = d.merge(e, on=ANAHTAR, suffixes=("", "_eski"))
fark = (m.p_dogru - m.p_dogru_eski).abs()
taban = ~m.yontem.str.contains("~")
print(f"=== {DOSYA}\nKurallar: {KURALLAR}\nYeniden üretim: {taban.sum()} taban satırı H6 koşusuyla eşleşti; en büyük p_doğru "
      f"farkı {fark[taban].max():.4f} (0,0001 civarı olmalı)")
for y, x in m[~taban].groupby("yontem"):
    print(f"  {y:20s} {len(x):5d} satır eşleşti; p_doğru farkı > 0,001 olan %{100 * (fark[x.index] > 1e-3).mean():.0f}")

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
print(rapor[:rapor.index("=== Hipotez")].strip())
cift_ozet, YONTEMLER = g["cift_ozet"], g["YONTEMLER"]


def ozet(yontem, grup):
    c = cift_ozet(yontem, TUM)
    return c[c.grup == grup].set_index("cift_id")


def esli(a, b, grup):
    """kayıp(a) − kayıp(b), ortak çiftlerde; şablon kimliğiyle."""
    A, Bq = ozet(a, grup), ozet(b, grup)
    o = A.index.intersection(Bq.index)
    return A.loc[o, "kayip"] - Bq.loc[o, "kayip"], A.loc[o, "sablon_id"]


def boot(f, sablon, rng):
    kume = [v.to_numpy() for _, v in f.groupby(sablon)]
    out = [np.median(np.concatenate([kume[i] for i in rng.integers(0, len(kume), len(kume))])) for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


def p2(x):
    return wilcoxon(x).pvalue if len(x) > 5 and x.abs().sum() else np.nan


rng = np.random.default_rng(TOHUM)

# --- 1. Her kural kaybı ne kadar azaltıyor? kayıp(taban) − kayıp(kural) > 0 = kural kaybı azaltıyor
print("\n=== Kayıp azalması: kayıp(taban) − kayıp(kural), bütün bütçeler, çift medyanı [şablon bootstrap GA]")
sat = []
for y in YONTEMLER:
    for kural in KURALLAR:
        for grup in ["hal", "kok", "olumsuzluk"]:
            f, s = esli(y, f"{y}~{kural}", grup)
            ga = boot(f, s, rng)
            sat.append(dict(yontem=y, kural=kural, grup=grup, n=len(f), medyan=f.median(), ga_alt=ga[0], ga_ust=ga[1],
                            p_cift=p2(f), p_sablon=p2(f.groupby(s).mean())))
print(pd.DataFrame(sat).round(3).to_string(index=False, formatters={"p_cift": "{:.2g}".format, "p_sablon": "{:.2g}".format}))

# --- 2. Asıl soru: ekli_fiil rastgeleden iyi mi? kayıp(rastgele) − kayıp(ekli_fiil) > 0 = kural rastgeleden iyi
print("\n=== Kural mı, rastgele mi: kayıp(rastgele) − kayıp(ekli_fiil); > 0 ise ekli_fiil rastgeleden iyi")
sat = []
for y in YONTEMLER:
    for grup in ["hal", "kok", "olumsuzluk"]:
        for karsi in [k for k in ["rastgele", "kelime"] if k in KURALLAR]:
            f, s = esli(f"{y}~{karsi}", f"{y}~ekli_fiil", grup)
            ga = boot(f, s, rng)
            sat.append(dict(yontem=y, karsilastirma=f"{karsi} − ekli_fiil", grup=grup, n=len(f), medyan=f.median(),
                            ga_alt=ga[0], ga_ust=ga[1], p_cift=p2(f), p_sablon=p2(f.groupby(s).mean())))
print(pd.DataFrame(sat).round(3).to_string(index=False, formatters={"p_cift": "{:.2g}".format, "p_sablon": "{:.2g}".format}))

# --- 3. Grup medyanları
print("\n=== Grup medyanı kayıp (çift başına, bütün bütçeler)")
tablo = []
for y in YONTEMLER:
    for tur in [""] + [f"~{k}" for k in KURALLAR]:
        tablo.append(cift_ozet(y + tur, TUM).groupby("grup").kayip.median().rename(y + tur))
print(pd.DataFrame(tablo).round(3).to_string())
