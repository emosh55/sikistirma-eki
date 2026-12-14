"""Aykırı belgelerin (Isolation Forest, %5; sonuclar/madencilik/aykiri_belgeler.csv) madencilik sonuçlarına etkisi (§35).

Altı aykırı belge (4 keşif, 2 doğrulama) çıkarılır; aynı ön işleme, aynı ayarlanmış hiperparametreler
(sonuclar/madencilik/siniflandirma.csv 'parametre'), keşifte eğitim, doğrulamada ölçüm. Ayrıca Apriori özeti
ve ön kayıtlı token testleri (H-T1–H-T5) aynı belgeler çıkarılarak. Çıktı: sonuclar/madencilik/aykiri_duyarlilik.csv
ve .txt.   python analiz/aykiri_duyarlilik.py"""
import ast, contextlib, io, sys, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, "analiz"); sys.path.insert(0, "deney")
import madencilik as M  # noqa: E402
from token_dogrulama import veri, testler  # noqa: E402

ayk = pd.read_csv(f"{M.CIKTI}/aykiri_belgeler.csv", index_col=0)
AYKIRI = set(ayk.index[ayk.iso_aykiri == True])  # noqa: E712
assert len(AYKIRI) == 6, AYKIRI
with contextlib.redirect_stdout(io.StringIO()):
    k, _ = M.on_isleme(M.veri_yukle("kesif"))
    dg, _ = M.on_isleme(M.veri_yukle("dogrulama"))
sinif = pd.read_csv(f"{M.CIKTI}/siniflandirma.csv")
satir, metin = [], []
for y in M.YONTEMLER:
    hedef = f"atildi_{y}"
    auc = {}
    for set_adi, oz in M.SETLER.items():
        prm = ast.literal_eval(sinif.query("yontem == @y and set == @set_adi and model == 'agac'").parametre.iloc[0])
        for ad, kk, dd in [("hepsi", k, dg), ("aykırısız", k[~k.belge_id.isin(AYKIRI)], dg[~dg.belge_id.isin(AYKIRI)])]:
            m, _ = M._model("agac"); m.set_params(**prm)
            p = m.fit(kk[oz], kk[hedef]).predict_proba(dd[oz])[:, 1]
            auc[(set_adi, ad)] = roc_auc_score(dd[hedef], p)
            satir.append(dict(yontem=y, set=set_adi, veri=ad, n_kesif_belge=kk.belge_id.nunique(),
                              n_dogrulama_belge=dd.belge_id.nunique(), dogrulama_auc=round(auc[(set_adi, ad)], 4)))
            print(satir[-1], flush=True)
    for ad in ["hepsi", "aykırısız"]:
        satir.append(dict(yontem=y, set="biçimbilim kazancı (+biçimbilim − +yüzey)", veri=ad,
                          dogrulama_auc=round(auc[("+biçimbilim", ad)] - auc[("+yüzey", ad)], 4)))
t = pd.DataFrame(satir)
t.to_csv(f"{M.CIKTI}/aykiri_duyarlilik.csv", index=False)
metin += ["== Sınıflandırma (gradyan artırmalı ağaç, aynı hiperparametreler), doğrulama AUC",
          t.pivot_table(index=["yontem", "set"], columns="veri", values="dogrulama_auc", sort=False).to_string(), ""]
ka, da = k[~k.belge_id.isin(AYKIRI)], dg[~dg.belge_id.isin(AYKIRI)]
for y in ["snapkv", "expected"]:
    with contextlib.redirect_stdout(io.StringIO()):
        _, oz1 = M.kurallar(k, dg, y)
        _, oz2 = M.kurallar(ka, da, y)
    metin += [f"== Apriori {y}: hepsi {oz1}", f"== Apriori {y}: aykırısız {oz2}"]
metin.append("")
for ad, kayit, ozf in [("Keşif", "sonuclar/token_kayit", "sonuclar/token_ozellik.csv.gz"),
                       ("Doğrulama", "sonuclar/token_kayit_dogrulama", "sonuclar/token_ozellik_dogrulama.csv.gz")]:
    v = veri(kayit, ozf)
    with contextlib.redirect_stdout(io.StringIO()):
        r = testler(v[~v.belge_id.isin(AYKIRI)])
    metin += [f"== Token testleri, {ad}, aykırı belgeler çıkarılmış",
              r[["hipotez", "ort_fark", "ga_alt", "ga_ust", "eksi_belge", "n_belge", "p_holm", "karar"]].to_string(index=False), ""]
open(f"{M.CIKTI}/aykiri_duyarlilik.txt", "w").write("\n".join(metin) + "\n")
print("\n".join(metin))
