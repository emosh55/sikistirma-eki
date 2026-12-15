# Veri madenciliği bölümü. GPU gerekmez. analiz/madencilik.ipynb bölüm bölüm çalıştırır.
#
# Ana veri seti token kaydı: TBMM metninde (iğne yok) her token, sıkıştırmanın onu tutup tutmadığı ve
# zeyrek ile çıkarılan biçimbilim özellikleri. Keşif: 54 belge, 432 000 token. Doğrulama: 48 belge, 384 000 token,
# farklı yasama yılları (notlar/token_onkayit.md). Model keşifte kurulur ve ayarlanır, doğrulamada bir kez ölçülür.
#
# Bölümler (her biri ayrı fonksiyon; notebook sırayla çağırır):
#   1 veri_yukle / on_isleme     ders kontrol listesindeki 16 adımın veri üzerinde gerçekten iş yaptığı yer
#   2 siniflandirma               "bu token atılır mı?" : konum / +yüzey / +biçimbilim özellik setleri,
#                                  iç içe gruplu doğrulama (belgeye göre), doğrulama belgelerinde tek ölçüm
#   3 onem                        özellik ailelerinin permütasyon önemi (doğrulama belgelerinde)
#   4 kurallar                    Apriori: hangi biçimbilim + konum birleşimleri atılmayla birlikte geliyor,
#                                  keşifte bulunan kurallar doğrulamada tekrar ediyor mu
#   5 belge_profili / aykiri      aykırı belgeler (Isolation Forest + IQR), tam önbellekte bile yanlış bağlamlar
#   6 kumeleme                    test çiftlerinin bozulma profillerinin kümelenmesi (k-means + Ward, siluet, ARI)
#   7 hata_siniflandirma          ana deneyin çiftlerinde "yanlış / karşı" sınıflandırması: tam K3, SnapKV + Expected,
#                                  sürümü ele veren sütunlar (ses, surum) yok, eğitim kuru koşu, ölçüm test
import glob
import os
import time

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, average_precision_score, confusion_matrix,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CIKTI = "sonuclar/madencilik"
YONTEMLER = ["snapkv", "expected", "knorm"]
BUTCE = 4096                  # ~8000 token'ın yarısı: tutulma oranının ortası
TOHUM = 0
os.makedirs(CIKTI, exist_ok=True)

KONUM = ["rel_poz", "son_uzaklik", "pencere", "kelime_basi"]
YUZEY = ["log_token_sikligi", "token_uzunluk", "buyuk_harf", "tur_noktalama", "tur_sayi", "tur_bosluk",
         "kelime_uzunluk", "log_kelime_sikligi", "kelime_tok_sayisi", "kelime_ici_sira", "kelimeyi_bitiriyor",
         "birden_cok_kelime", "kesme"]
HALLER = ["yönelme", "bulunma", "ayrılma", "belirtme", "ilgi", "araç"]
POSLAR = ["Noun", "Adj", "Verb", "Adv", "Conj", "Pron", "Postp", "Det", "Num"]
BICIM = (["ek_var", "kok_payi", "kelime_ek_sayisi", "n_analiz", "olumsuzluk_eki", "kelime_olumsuz", "zaman_eki",
          "iyelik_eki", "cogul_eki", "hal_eki"] + [f"hal_{h}" for h in HALLER] + [f"pos_{p}" for p in POSLAR])
SETLER = {"konum": KONUM, "+yüzey": KONUM + YUZEY, "+biçimbilim": KONUM + YUZEY + BICIM}


# ---------------------------------------------------------------- 1. veri ve ön işleme

def veri_yukle(bolum):
    """bolum: 'kesif' (54 belge) ya da 'dogrulama' (48 belge). Tutulma kaydı + özellikler, (belge, konum) ile."""
    ek = "" if bolum == "kesif" else "_dogrulama"
    kayit = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""])
                       for f in sorted(glob.glob(f"sonuclar/token_kayit{ek}/*.csv.gz"))], ignore_index=True)
    oz = pd.read_csv(f"sonuclar/token_ozellik{ek}.csv.gz", keep_default_na=False, na_values=[""])
    d = kayit.merge(oz, on=["belge_id", "belge_poz"], how="inner", validate="1:1")
    assert len(d) == len(kayit) == len(oz), "kayıt ve özellik dosyası birebir eşleşmeli"
    d["bolum"] = bolum
    return d


def on_isleme(d, rapor=True):
    """Ders kontrol listesi. Her adım bir şey yaptığında ne yaptığı yazılır (A1–A16 etiketleri notebook'ta)."""
    say = {}
    say["satir_once"] = len(d)
    # [A10] tekrar: aynı belgede aynı konum iki kez olamaz
    say["tekrar"] = int(d.duplicated(["belge_id", "belge_poz"]).sum())
    d = d.drop_duplicates(["belge_id", "belge_poz"])
    # [A11] eksik değer: kelime olmayan token'larda (noktalama, sayı, boşluk) biçimbilim alanları boş
    eksik = d[BICIM_HAM].isnull().mean().round(3)
    say["kelime_disi_token"] = int((d.tur != "kelime").sum())
    # [A7] fillna: kelime dışı token'da "ek yok" anlamına gelen 0; hal ve pos boşsa "yok" kategorisi
    sayisal = ["kelime_uzunluk", "kelime_sikligi", "n_analiz", "kelime_ek_sayisi", "kelime_olumsuz", "kok_payi",
               "ek_var", "kesme", "hal_eki", "olumsuzluk_eki", "zaman_eki", "iyelik_eki", "cogul_eki",
               "kelimeyi_bitiriyor", "birden_cok_kelime", "kelime_tok_sayisi", "kelime_ici_sira"]
    d[sayisal] = d[sayisal].fillna(0)
    d["kok_payi"] = np.where(d.tur == "kelime", d.kok_payi, 0)
    d["kelime_hal"] = d.kelime_hal.fillna("yok")
    d["pos"] = d.pos.fillna("yok")
    d["metin"] = d.metin.fillna("")
    # [A9] dropna: zeyrek'in çözemediği kelimeler (n_analiz = 0) silinmez, işaretlenir; satır atılmaz
    say["zeyrek_cozemedi"] = int(((d.tur == "kelime") & (d.n_analiz == 0)).sum())
    # türetilmiş özellikler
    n = d.groupby("belge_id").belge_poz.transform("max") + 1
    d["rel_poz"] = d.belge_poz / n
    d["son_uzaklik"] = np.log1p(n - 1 - d.belge_poz)
    d["log_token_sikligi"] = np.log1p(d.token_sikligi)
    d["log_kelime_sikligi"] = np.log1p(d.kelime_sikligi)
    d["token_uzunluk"] = (d.kar_son - d.kar_bas).clip(lower=0)
    d["buyuk_harf"] = d.metin.str.strip().str[:1].str.isupper().fillna(False).astype(int)
    # [A13] kodlama: kategorik -> 0/1 sütunlar
    for t in ["noktalama", "sayi", "bosluk"]:
        d[f"tur_{t}"] = (d.tur == t).astype(int)
    for h in HALLER:
        d[f"hal_{h}"] = (d.kelime_hal == h).astype(int)
    for p in POSLAR:
        d[f"pos_{p}"] = (d.pos == p).astype(int)
    # [A12] aykırı değer: çok uzun kelimeler (IQR); silinmez, kırpılır (ağaç modeli etkilenmez, lojistik etkilenir)
    q1, q3 = d.kelime_uzunluk.quantile([.25, .75])
    ust = q3 + 1.5 * (q3 - q1)
    say["aykiri_kelime_uzunluk"] = int((d.kelime_uzunluk > ust).sum())
    d["kelime_uzunluk"] = d.kelime_uzunluk.clip(upper=ust)
    # hedef: bütçe 4096'da kafaların yarısından azı tutuyorsa "atıldı"
    for y in YONTEMLER:
        d[f"atildi_{y}"] = (d[f"{y}_{BUTCE}"] < 0.5).astype(int)
    if rapor:
        print("ön işleme:", say)
        print("kelime dışı token'larda boş olan biçimbilim alanı payı (tüm satırlarda):", eksik.to_dict())
    return d, say


BICIM_HAM = ["kelime_hal", "pos", "ek_var", "kok_payi", "n_analiz"]


# ---------------------------------------------------------------- 2. sınıflandırma

def _model(tur):
    if tur == "lojistik":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)), {"logisticregression__C": [0.01, 0.1, 1, 10]}
    return (HistGradientBoostingClassifier(random_state=TOHUM, early_stopping=False),
            {"learning_rate": [0.05, 0.1, 0.2], "max_depth": [3, 6, None], "max_iter": [100, 200],
             "min_samples_leaf": [20, 100]})


def ayarla(X, y, grup, tur, n_iter=6):
    """İç döngü: keşif belgelerinde belgeye göre 3 katlı gruplu doğrulamayla rastgele arama."""
    m, izgara = _model(tur)
    n_kombi = int(np.prod([len(v) for v in izgara.values()]))
    s = RandomizedSearchCV(m, izgara, n_iter=min(n_iter, n_kombi), scoring="roc_auc", cv=GroupKFold(3),
                           random_state=TOHUM, n_jobs=-1)
    s.fit(X, y, groups=grup)
    return s


def belge_bootstrap(y, p, belge, f, B=500):
    rng = np.random.default_rng(TOHUM)
    ub = np.unique(belge)
    ix = {b: np.where(belge == b)[0] for b in ub}
    out = []
    for _ in range(B):
        sec = np.concatenate([ix[b] for b in rng.choice(ub, len(ub))])
        out.append(f(y[sec], p[sec]))
    return np.percentile(out, [2.5, 97.5])


def siniflandirma(k, dg, yontemler=YONTEMLER, ornek=150_000, ic_ice=True):
    """Her yöntem ve özellik seti için: keşifte ayar (iç döngü), doğrulamada ölçüm. ic_ice=True ise ayrıca keşif
    içinde 5 katlı iç içe doğrulama (dış döngü) ile tarafsız keşif skoru. ornek: ayar için keşiften alt örnek."""
    rng = np.random.default_rng(TOHUM)
    sat, modeller = [], {}
    for y in yontemler:
        hedef = f"atildi_{y}"
        alt = k.iloc[rng.choice(len(k), min(ornek, len(k)), replace=False)]
        for set_adi, oz in SETLER.items():
            for tur in ["lojistik", "agac"]:
                t = time.time()
                s = ayarla(alt[oz], alt[hedef], alt.belge_id, tur)
                m = s.best_estimator_.fit(k[oz], k[hedef])
                p = m.predict_proba(dg[oz])[:, 1]
                yy = dg[hedef].to_numpy()
                ga = belge_bootstrap(yy, p, dg.belge_id.to_numpy(), roc_auc_score, B=200)
                r = dict(yontem=y, set=set_adi, model=tur, ic_ayar_auc=round(float(s.best_score_), 4),
                         dogrulama_auc=round(roc_auc_score(yy, p), 4), ga_alt=round(float(ga[0]), 4), ga_ust=round(float(ga[1]), 4),
                         dogrulama_pr_auc=round(average_precision_score(yy, p), 4),
                         dogruluk=round(accuracy_score(yy, p > .5), 4), pozitif_orani=round(float(yy.mean()), 3),
                         parametre=str(s.best_params_), sure_sn=round(time.time() - t))
                if ic_ice and set_adi == "+biçimbilim" and tur == "agac":
                    # iç içe doğrulama: süre için 60 000 token'lık alt örnekte, dış 5 kat (belgeye göre)
                    ia = alt.iloc[:60_000]
                    dis = []
                    for tr, te in GroupKFold(5).split(ia, groups=ia.belge_id):
                        a = ia.iloc[tr]
                        si = ayarla(a[oz], a[hedef], a.belge_id, tur, n_iter=4)
                        b = ia.iloc[te]
                        dis.append(roc_auc_score(b[hedef], si.best_estimator_.predict_proba(b[oz])[:, 1]))
                    r["ic_ice_kesif_auc"] = round(float(np.mean(dis)), 4)
                sat.append(r)
                modeller[(y, set_adi, tur)] = (m, p)
                print(r)
        # taban: hep çoğunluk sınıfı
        d0 = DummyClassifier(strategy="prior").fit(k[KONUM], k[hedef])
        sat.append(dict(yontem=y, set="taban (Dummy)", model="-", dogrulama_auc=0.5,
                        dogruluk=round(accuracy_score(dg[hedef], d0.predict(dg[KONUM])), 4),
                        pozitif_orani=round(dg[hedef].mean(), 3)))
    return pd.DataFrame(sat), modeller


def kazanc(dg, modeller, y, a="+biçimbilim", b="+yüzey", tur="agac"):
    """Doğrulama belgelerinde AUC farkı, belge bootstrap'lı %95 GA."""
    yy = dg[f"atildi_{y}"].to_numpy()
    pa, pb = modeller[(y, a, tur)][1], modeller[(y, b, tur)][1]
    belge = dg.belge_id.to_numpy()
    rng = np.random.default_rng(TOHUM)
    ub = np.unique(belge)
    ix = {q: np.where(belge == q)[0] for q in ub}
    out = []
    for _ in range(300):
        s = np.concatenate([ix[q] for q in rng.choice(ub, len(ub))])
        out.append(roc_auc_score(yy[s], pa[s]) - roc_auc_score(yy[s], pb[s]))
    return roc_auc_score(yy, pa) - roc_auc_score(yy, pb), np.percentile(out, [2.5, 97.5])


def karisiklik(dg, modeller, y, set_adi="+biçimbilim", tur="agac"):
    yy = dg[f"atildi_{y}"].to_numpy()
    p = modeller[(y, set_adi, tur)][1]
    return pd.DataFrame(confusion_matrix(yy, p > .5), index=["gerçek: tutuldu", "gerçek: atıldı"],
                        columns=["tahmin: tutuldu", "tahmin: atıldı"])


# ---------------------------------------------------------------- 3. önem

AILELER = {"konum": KONUM, "yüzey": YUZEY, "hal eki": ["hal_eki"] + [f"hal_{h}" for h in HALLER],
           "olumsuzluk": ["olumsuzluk_eki", "kelime_olumsuz"], "öbür ekler": ["ek_var", "kok_payi", "kelime_ek_sayisi",
           "zaman_eki", "iyelik_eki", "cogul_eki", "n_analiz"], "sözcük türü": [f"pos_{p}" for p in POSLAR]}


def onem(dg, modeller, y, n=60_000, tekrar=5):
    """Özellik ailesi başına permütasyon önemi: ailenin bütün sütunları birlikte karıştırılır, AUC düşüşü."""
    m = modeller[(y, "+biçimbilim", "agac")][0]
    oz = SETLER["+biçimbilim"]
    alt = dg.sample(min(n, len(dg)), random_state=TOHUM)
    X, yy = alt[oz].copy(), alt[f"atildi_{y}"].to_numpy()
    taban = roc_auc_score(yy, m.predict_proba(X)[:, 1])
    rng = np.random.default_rng(TOHUM)
    sat = []
    for aile, sut in AILELER.items():
        dus = []
        for _ in range(tekrar):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[sut] = Xp[sut].to_numpy()[perm]
            dus.append(taban - roc_auc_score(yy, m.predict_proba(Xp)[:, 1]))
        sat.append(dict(yontem=y, aile=aile, sutun=len(sut), auc_dusus=round(np.mean(dus), 4), sd=round(np.std(dus), 4)))
    return pd.DataFrame(sat).sort_values("auc_dusus", ascending=False)


# ---------------------------------------------------------------- 4. ilişki kuralları

BICIM_OGE = ("hal=", "olumsuzluk_eki", "zaman_eki", "token_ekte", "pos=")


def islemler(d, y):
    """Kelime token'ları, her biri bir 'sepet'. "yok" öğeleri (ek yok, hal yok) sepete girmez: her yerde bulunan,
    bilgi taşımayan öğeler kural listesini doldurur (ilk denemede 'zaman_yok & ...' gibi kurallar listeyi kapladı)."""
    w = d[d.tur == "kelime"]
    t = pd.DataFrame({
        "hal": np.where(w.kelime_hal != "yok", "hal=" + w.kelime_hal.astype(str), ""),
        "pos": np.where(w.pos != "yok", "pos=" + w.pos.astype(str), ""),
        "olumsuz": np.where(w.olumsuzluk_eki == 1, "olumsuzluk_eki", ""),
        "zaman": np.where(w.zaman_eki == 1, "zaman_eki", ""),
        "ek": np.where(w.ek_var == 1, "token_ekte", "token_kokte"),
        "yer": np.where(w.kelime_basi == 1, "kelime_basi", "kelime_ici"),
        "konum": pd.cut(w.rel_poz, [-.01, .1, .9, 1.01], labels=["konum=ilk_%10", "konum=orta", "konum=son_%10"]).astype(str),
        "sonuc": np.where(w[f"atildi_{y}"] == 1, "ATILDI", "TUTULDU")})
    b = pd.get_dummies(t, prefix="", prefix_sep="").astype(bool)
    return b.drop(columns=[c for c in [""] if c in b.columns])


def kurallar(k, dg, y, min_destek=0.005, max_len=4, en_cok=12, sonuc="ATILDI", esik=0.02):
    """Keşifte Apriori, sonucu `sonuc` olan kurallar. Fazlalık budaması: bir kural, öncülünün her alt kümesiyle
    kurulan kuraldan en az `esik` daha yüksek güven vermiyorsa atılır (ör. 'A & kelime_ici' ≈ 'A'). İki tablo:
    hepsi ve en az bir biçimbilim öğesi içerenler. Aynı kurallar doğrulama belgelerinde yeniden ölçülür."""
    from itertools import combinations
    from mlxtend.frequent_patterns import apriori, association_rules
    tk, td = islemler(k, y), islemler(dg, y)
    sik = apriori(tk, min_support=min_destek, use_colnames=True, max_len=max_len)
    r = association_rules(sik, metric="lift", min_threshold=1.0)
    r = r[r.consequents == frozenset({sonuc})].copy()
    taban_k, taban_d = tk[sonuc].mean(), td[sonuc].mean()
    guven = dict(zip(r.antecedents, r.confidence))
    def alt_en_iyi(a):
        alt = [guven.get(frozenset(c), taban_k) for n in range(1, len(a)) for c in combinations(a, n)]
        return max(alt + [taban_k])
    r["alt_kume_guven"] = r.antecedents.apply(alt_en_iyi)
    r = r[r.confidence >= r.alt_kume_guven + esik]
    def dogrula(ant):
        m = td[list(ant)].all(axis=1)
        return (m & td[sonuc]).mean(), td[sonuc][m].mean() if m.any() else np.nan
    r["kosul"] = r.antecedents.apply(lambda s: " & ".join(sorted(s)))
    r[["dogrulama_destek", "dogrulama_guven"]] = [dogrula(a) for a in r.antecedents]
    r["dogrulama_kaldirac"] = r.dogrulama_guven / taban_d
    r["bicim"] = r.antecedents.apply(lambda s: any(o.startswith(BICIM_OGE) for o in s))
    sut = ["kosul", "support", "confidence", "lift", "dogrulama_destek", "dogrulama_guven", "dogrulama_kaldirac"]
    r = r.sort_values("lift", ascending=False)
    from scipy.stats import spearmanr
    ozet = dict(yontem=y, sonuc=sonuc, taban_kesif=round(taban_k, 3), taban_dogrulama=round(taban_d, 3),
                kural=len(r), bicim_iceren=int(r.bicim.sum()),
                dogrulamada_kaldirac_1_ustu=round((r.dogrulama_kaldirac > 1).mean(), 3),
                kaldirac_spearman=round(spearmanr(r.lift, r.dogrulama_kaldirac)[0], 3) if len(r) > 2 else np.nan)
    print(ozet)
    return r[sut + ["bicim"]].head(en_cok).round(3), ozet


def hal_tablosu(k, dg):
    """Kurala gerek bırakmayan düz tablo: hal ekli kelimelerde ek token'ının (kelime içi, ek_var) atılma oranı,
    hal türüne ve yönteme göre, keşif ve doğrulamada ayrı."""
    sat = []
    for bolum, d in [("kesif", k), ("dogrulama", dg)]:
        w = d[(d.tur == "kelime") & (d.ek_var == 1)]
        for y in YONTEMLER:
            g = w.groupby("kelime_hal")[f"atildi_{y}"].agg(["mean", "size"])
            for h, (m, n) in g.iterrows():
                sat.append(dict(bolum=bolum, yontem=y, hal=h, atilma=round(m, 3), token=int(n)))
    t = pd.DataFrame(sat)
    return t.pivot_table(index=["yontem", "hal"], columns="bolum", values="atilma").round(3)


# ---------------------------------------------------------------- 6. kümeleme

def cift_profilleri(dosya="sonuclar/test.csv", yontemler=("snapkv", "expected"), butceler=(2048, 3072, 4096, 5120)):
    """Test çiftlerinin bozulma profili. Tam önbellekte doğru bağlamlar (K3'ün 1. şartı); çiftin iki sürümü ve
    konumları üzerinden ortalama. Her (yöntem × bütçe) için iki sayı: olasılığın ne kadarı karşı seçeneğe kaydı
    (karıştırma) ve ne kadarı "metinde yok"a kaydı (unutma). Olasılık farkı kullanılır: log oranlı ayrım ölçüsü 18,4'te tavana dayanıyor, olasılık dayanmaz.
    Knorm ayrı tutulur (bilgi kaybolunca 'yok' demek yerine tahmin ediyor). 6144 ve üstü bütçelerde kayıp ~0, profile girmez."""
    a = pd.read_csv(dosya, low_memory=False)
    a["butce"] = a.butce.fillna(0)
    a = a[a.yontem != "ignesiz"]
    tam = a[a.yontem == "tam"]
    tam = tam[(tam.cevap == "dogru") & (tam[["p_dogru", "p_karsi", "p_yok"]].max(axis=1) >= 0.5)][["cift_id", "surum", "konum", "p_karsi", "p_yok"]]
    s = a[a.yontem.isin(yontemler) & a.butce.isin(butceler)].merge(tam, on=["cift_id", "surum", "konum"],
                                                                     suffixes=("", "_tam"))
    s["karsiya"] = s.p_karsi - s.p_karsi_tam
    s["yoka"] = s.p_yok - s.p_yok_tam
    p = s.pivot_table(index="cift_id", columns=["yontem", "butce"], values=["karsiya", "yoka"], aggfunc="mean").dropna()
    p.columns = [f"{o}_{y}_{int(b)}" for o, y, b in p.columns]
    bilgi = a.drop_duplicates("cift_id").set_index("cift_id")[["kategori", "ek_turu", "sablon_id"]]
    bilgi["tam_p_karsi"] = tam.groupby("cift_id").p_karsi.mean()   # kümelemeye girmez, yorum için
    bilgi["grup"] = np.select([bilgi.ek_turu == "e/den", bilgi.kategori == "olumsuzluk", bilgi.kategori == "kok",
                               bilgi.kategori == "yokluk_eki"], ["hal", "olumsuzluk", "kok", "yokluk"], "hal_yakin")
    return p, bilgi.loc[p.index]


def kumeleme(p, bilgi, k_aralik=range(2, 9), k_sabit=None):
    """k siluetle seçilir; k_sabit verilirse o k kullanılır (siluet tablosu yine raporlanır)."""
    X = StandardScaler().fit_transform(p)
    sil = {k: silhouette_score(X, KMeans(k, n_init=20, random_state=TOHUM).fit_predict(X)) for k in k_aralik}
    k_en = k_sabit or max(sil, key=sil.get)
    km = KMeans(k_en, n_init=20, random_state=TOHUM).fit_predict(X)
    ward = AgglomerativeClustering(k_en, linkage="ward").fit_predict(X)
    sonuc = {
        "siluet": {k: round(v, 3) for k, v in sil.items()}, "k": k_en,
        "ARI_kmeans_ward": round(adjusted_rand_score(km, ward), 3),
        "ARI_kmeans_grup": round(adjusted_rand_score(km, bilgi.grup), 3),
        "ARI_kmeans_sablon": round(adjusted_rand_score(km, bilgi.sablon_id), 3),
    }
    b = bilgi.assign(kume=km)
    bilesim = pd.crosstab(b.kume, b.grup)
    profil = p.assign(kume=km).groupby("kume").mean().round(2)
    ozet = pd.DataFrame({"cift": b.groupby("kume").size(),
                         "karsiya_kayma": p.filter(like="karsiya").mean(1).groupby(km).mean().round(3),
                         "yoka_kayma": p.filter(like="yoka").mean(1).groupby(km).mean().round(3),
                         "tam_onbellekte_p_karsi": b.groupby("kume").tam_p_karsi.mean().round(3)})
    # her kümede bir grubun fazla temsil edilip edilmediği: Fisher kesin testi (küme içi / dışı × grup içi / dışı)
    from scipy.stats import fisher_exact
    zen = []
    for c in sorted(set(km)):
        for g in bilesim.columns:
            t = pd.crosstab(b.kume == c, b.grup == g).reindex(index=[True, False], columns=[True, False], fill_value=0)
            o, pv = fisher_exact(t.to_numpy(), alternative="greater")
            zen.append(dict(kume=c, grup=g, kumede=int(t.loc[True, True]), kume_boyu=int(t.loc[True].sum()),
                            grup_boyu=int(t[True].sum()), p=round(pv, 4)))
    zen = pd.DataFrame(zen)
    from statsmodels.stats.multitest import multipletests
    zen["p_holm"] = multipletests(zen.p, method="holm")[1].round(4)
    return sonuc, bilesim, ozet, profil, km, zen


# ---------------------------------------------------------------- 7. hata sınıflandırması

def hata_verisi(dosya):
    """SnapKV + Expected satırları, tam K3 (tam önbellekte doğru ve çift-konumda tam ayrım >= 4,4)."""
    a = pd.read_csv(dosya, low_memory=False)
    a["butce"] = a.butce.fillna(0)
    a = a[a.yontem != "ignesiz"]
    E = 1e-4
    ps0 = np.where(a.surum == "v1", a.p_dogru, a.p_karsi)
    ps1 = np.where(a.surum == "v1", a.p_karsi, a.p_dogru)
    a["L"] = np.log((ps0 + E) / (ps1 + E))
    tam = a[a.yontem == "tam"]
    ok = tam[(tam.cevap == "dogru") & (tam[["p_dogru", "p_karsi", "p_yok"]].max(axis=1) >= 0.5)][["cift_id", "surum", "konum"]]
    a = a.merge(ok, on=["cift_id", "surum", "konum"])
    t = tam.merge(ok).pivot_table(index=["cift_id", "konum"], columns="surum", values="L").dropna()
    gecen = (t.v1 - t.v2 >= 4.4)
    gecen = gecen[gecen].reset_index()[["cift_id", "konum"]]
    a = a.merge(gecen, on=["cift_id", "konum"])
    a = a[a.yontem.isin(["snapkv", "expected"])].copy()
    a["dogru_degil"] = (a.cevap != "dogru").astype(int)
    a["karsi"] = (a.cevap == "karsi").astype(int)
    for c in ["ek_tok", "fark_tok", "govde_samanlikta"]:
        a[c] = pd.to_numeric(a[c], errors="coerce").fillna(0)
    return a


HATA_SAYI = ["butce_orani", "igne_konum", "igne_tok", "kelime_tok", "ek_tok", "fark_tok", "log_p_igne", "log_p_kelime"]
HATA_KAT = {"temel": ["yontem", "konum"], "+kategori": ["yontem", "konum", "kategori"],
            "+ek türü": ["yontem", "konum", "kategori", "ek_turu", "fiil_yonu"]}   # ses ve surum YOK: sürümü ele veriyor


def hata_X(a, set_adi, sutunlar=None):
    X = pd.get_dummies(a[HATA_SAYI + HATA_KAT[set_adi]], columns=HATA_KAT[set_adi], dtype=float)
    return X.reindex(columns=sutunlar, fill_value=0.0) if sutunlar is not None else X


def hata_siniflandirma(egitim="sonuclar/kuru_kosu.csv", test="sonuclar/test.csv"):
    """Eğitim: kuru koşu (eğitim + geliştirme çiftleri). Ayar: şablona göre gruplu iç döngü. Ölçüm: test çiftleri, bir kez."""
    tr, te = hata_verisi(egitim), hata_verisi(test)
    sat = []
    for hedef in ["dogru_degil", "karsi"]:
        for set_adi in HATA_KAT:
            Xtr = hata_X(tr, set_adi)
            Xte = hata_X(te, set_adi, Xtr.columns)
            s = ayarla(Xtr, tr[hedef], tr.sablon_id, "agac", n_iter=8)
            p = s.best_estimator_.predict_proba(Xte)[:, 1]
            sat.append(dict(hedef=hedef, set=set_adi, egitim_satir=len(tr), test_satir=len(te),
                            test_pozitif=round(te[hedef].mean(), 3), test_pr_auc=round(average_precision_score(te[hedef], p), 3),
                            test_roc_auc=round(roc_auc_score(te[hedef], p), 3)))
    return pd.DataFrame(sat)


# ---------------------------------------------------------------- 5. aykırı değer

def belge_profili(k, dg):
    """Belge başına özet (102 belge): her yöntemin atma oranı, token türü payları, ortalama ek sayısı."""
    d = pd.concat([k, dg])
    g = d.groupby("belge_id")
    p = pd.DataFrame({**{f"atilma_{y}": g[f"atildi_{y}"].mean() for y in YONTEMLER},
                      "pay_noktalama": g.tur_noktalama.mean(), "pay_sayi": g.tur_sayi.mean(),
                      "pay_buyuk_harf": g.buyuk_harf.mean(), "ort_ek_sayisi": g.kelime_ek_sayisi.mean(),
                      "zeyrek_cozemedi": g.apply(lambda x: ((x.tur == "kelime") & (x.n_analiz == 0)).mean()),
                      "bolum": g.bolum.first()})
    return p


def aykiri(p, oran=0.05):
    """İki yol: (1) Isolation Forest, belge profilinin bütününe bakar; (2) IQR, her sütuna tek tek.
    Aykırı belgeler silinmez; profilleri medyanla yan yana verilir (neden aykırı olduklarını görmek için)."""
    from sklearn.ensemble import IsolationForest
    sut = [c for c in p.columns if c != "bolum"]
    X = StandardScaler().fit_transform(p[sut])
    iso = IsolationForest(contamination=oran, random_state=TOHUM, n_estimators=500).fit(X)
    p = p.assign(iso_skor=-iso.score_samples(X).round(3), iso_aykiri=iso.predict(X) == -1)
    q1, q3 = p[sut].quantile(.25), p[sut].quantile(.75)
    iqr = (p[sut] < q1 - 1.5 * (q3 - q1)) | (p[sut] > q3 + 1.5 * (q3 - q1))
    p["iqr_aykiri_sutun"] = iqr.apply(lambda r: ", ".join(r.index[r]), axis=1)
    ozet = pd.concat([p[p.iso_aykiri].sort_values("iso_skor", ascending=False),
                      p[sut].median().to_frame("MEDYAN").T]).round(3)
    return p, ozet, iqr.sum().rename("iqr_aykiri_belge")


def tam_yanlis(dosya="sonuclar/test.csv"):
    """Çift düzeyi aykırılar: sıkıştırma olmadan bile yanlış cevaplanan bağlamlar, gruba göre."""
    a = pd.read_csv(dosya, low_memory=False)
    t = a[a.yontem == "tam"].copy()
    t["grup"] = np.select([t.ek_turu == "e/den", t.kategori == "olumsuzluk", t.kategori == "kok",
                           t.kategori == "yokluk_eki"], ["hal", "olumsuzluk", "kok", "yokluk"], "hal_yakin")
    return t.groupby("grup").agg(baglam=("cevap", "size"), yanlis=("cevap", lambda c: int((c != "dogru").sum())),
                                 karsi=("cevap", lambda c: int((c == "karsi").sum())),
                                 yok=("cevap", lambda c: int((c == "yok").sum())))
