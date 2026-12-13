# Rapor ve sunum için şekil verileri ve tablolar (ders, 8 Kasım). KEŞİF değil, yeni analiz yok: eldeki sonuçları
# çizime hazır hale getirir. Grafik çizmez (şekilleri Emre ve Mert çizer); sonuclar/rapor/ altına CSV ve tablolar.md yazar.
# Ön işleme (iğnesiz eleme, K3, L, ayrım, kayıp, eğilim) ön kayıtlı analiz/test_analiz.py'nin kendisiyle yapılır,
# H5 ve H6 sayıları da kendi kilitli betikleriyle (geri_analiz.py, koruma_test_analiz.py). GPU gerekmez.
# Kullanım: analiz/rapor.ipynb
import contextlib
import glob
import io
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

CIKTI = "sonuclar/rapor"
MAD = "sonuclar/madencilik"
B, TOHUM = 1000, 0                       # betimsel güven aralıkları (şablon bootstrap); hipotez GA'ları kendi betiklerinden
YONTEMLER = ["snapkv", "expected", "knorm"]
GRUPLAR = ["hal", "kok", "olumsuzluk"]
TUM, UST, ALT = (2048, 7168), (5120, 7168), (2048, 4096)
KURULUMLAR = {"Qwen3-8B, Türkçe": "sonuclar/test.csv",
              "Llama-3.1-8B, Türkçe": "sonuclar/llama_test.csv",
              "Qwen3-4B, Türkçe": "sonuclar/qwen4b_test.csv",
              "Qwen3-8B, İngilizce": "sonuclar/ingilizce_test.csv"}
AD = {"snapkv": "SnapKV", "expected": "ExpectedAttention", "knorm": "Knorm",
      "hal": "hal eki (-e/-den)", "kok": "kök", "olumsuzluk": "olumsuzluk"}

_DUY = 'hipotezler(aralik_A3=ALT, kosul=lambda x: x.ayrim_tam >= 15, baslik="Duyarlılık: yalnız tam önbellekte ayrım >= 15 (betimsel, Holm dışı)")'
_ONBELLEK = {}
os.makedirs(CIKTI, exist_ok=True)


# ---------------------------------------------------------------- ortak: kilitli betikleri sessizce çalıştır
def _calistir(yol, argv, degistir=None):
    kaynak = open(yol, encoding="utf-8").read()
    for eski, yeni in (degistir or []):
        assert kaynak.count(eski) == 1, (yol, eski)
        kaynak = kaynak.replace(eski, yeni)
    g, eski_argv = {"__name__": "rapor_ic"}, sys.argv
    sys.argv = [yol, *argv]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as tampon:
            exec(compile(kaynak, yol, "exec"), g)
    finally:
        sys.argv = eski_argv
    g["_cikti"] = tampon.getvalue()
    return g


def on_islem(dosya, esik=None):
    """test_analiz.py'yi `dosya` üstünde çalıştırır, globallerini döndürür (d, w, ana, rapor, cift_ozet ...).
    Tek fark (öbür betiklerdeki gibi): boş grupta çöken duyarlılık satırı try içinde. esik: K3 ayrım eşiği (keşif için)."""
    anahtar = (dosya, esik)
    if anahtar not in _ONBELLEK:
        degistir = [(_DUY, f"try:\n    {_DUY}\nexcept ValueError as e:\n    print('Duyarlılık atlandı (boş grup):', e)")]
        if esik is not None:
            degistir.append(("ESIK_AYRIM = 4.4 ", f"ESIK_AYRIM = {esik} "))
        _ONBELLEK[anahtar] = _calistir("analiz/test_analiz.py", [dosya], degistir)
    return _ONBELLEK[anahtar]


def kilitli(betik, dosya):
    """geri_analiz.py / koruma_test_analiz.py gibi kilitli betikleri çalıştırır; `r` (hipotez tablosu) globallerde."""
    anahtar = (betik, dosya)
    if anahtar not in _ONBELLEK:
        _ONBELLEK[anahtar] = _calistir(betik, [dosya])
    return _ONBELLEK[anahtar]


def _kumeler(x, col):
    return [v[col].to_numpy() for _, v in x.groupby("sablon_id")]


def sablon_boot(x, col, f=np.median, rng=None):
    """Şablon düzeyinde küme bootstrap ile f'nin %95 aralığı (aynı şablondan gelen çiftler birlikte çekilir)."""
    rng = rng or np.random.default_rng(TOHUM)
    k = _kumeler(x, col)
    if len(k) < 2:
        return np.nan, np.nan
    out = [f(np.concatenate([k[i] for i in rng.integers(0, len(k), len(k))])) for _ in range(B)]
    return tuple(np.percentile(out, [2.5, 97.5]))


def _kaydet(t, ad):
    t.to_csv(f"{CIKTI}/{ad}", index=False)
    return t


def _baglam(g):
    """Bağlam (çift × sürüm × konum × yöntem × bütçe) düzeyinde satırlar: iğnesiz eleme + K3'ün iki şartı.
    Tam önbellekteki p_doğru eklenir; düşüş = p_doğru_tam − p_doğru (tavanı olmayan ölçü, duyarlilik_tavan.py ile aynı)."""
    d, w = g["d"], g["w"]
    x = d.merge(w[["cift_id", "konum", "yontem", "butce"]].drop_duplicates(), on=["cift_id", "konum", "yontem", "butce"])
    tb = x[x.yontem == "tam"][["cift_id", "surum", "konum", "p_dogru"]].rename(columns={"p_dogru": "p_dogru_tam"})
    x = x.merge(tb, on=["cift_id", "surum", "konum"])
    x["dusus"] = x.p_dogru_tam - x.p_dogru
    return x


# ---------------------------------------------------------------- Ş2: cevap türleri
def cevap_turleri(dosya="sonuclar/test.csv"):
    """Bütçeye göre cevap türleri (doğru / metinde yok / karşı / kararsız), grup ve yöntem başına.
    Satırlar test_analiz.py'nin 'Cevap türleri' tablosuyla aynı: iğnesiz eleme + tam önbellekte doğru bağlamlar."""
    d = on_islem(dosya)["d"]
    x = d[d.grup.isin(GRUPLAR) & d.yontem.isin(YONTEMLER + ["tam"])]
    t = pd.crosstab([x.yontem, x.grup, x.butce], x.karar, normalize="index").reset_index()
    t.insert(3, "n_baglam", x.groupby(["yontem", "grup", "butce"]).size().to_numpy())
    for c in ["dogru", "yok", "karsi", "kararsiz"]:
        t[c] = t.get(c, 0.0).round(4)
    t["butce"] = t.butce.astype(int)
    t["yontem"] = pd.Categorical(t.yontem, ["tam"] + YONTEMLER)
    t = t.sort_values(["yontem", "grup", "butce"])[["yontem", "grup", "butce", "n_baglam", "dogru", "yok", "karsi", "kararsiz"]]
    return _kaydet(t, "cevap_turleri.csv")


# ---------------------------------------------------------------- Ş3: olumlu / olumsuz sürüm
def olumsuzluk_surum(dosya="sonuclar/test.csv"):
    """Olumsuzluk çiftlerinde, olumlu (v1) ve olumsuz (v2) sürümde üç seçeneğin ortalama olasılığı, bütçeye göre.
    Önce çift başına ortalama, sonra çiftler üstünde ortalama; GA şablon bootstrap."""
    x = _baglam(on_islem(dosya))
    x = x[(x.grup == "olumsuzluk") & x.yontem.isin(YONTEMLER + ["tam"])]
    sat, rng = [], np.random.default_rng(TOHUM)
    for (y, b, s), v in x.groupby(["yontem", "butce", "surum"]):
        c = v.groupby(["cift_id", "sablon_id"])[["p_dogru", "p_yok", "p_karsi"]].mean().reset_index()
        lo, hi = sablon_boot(c, "p_dogru", np.mean, rng)
        sat.append(dict(yontem=y, butce=int(b), surum={"v1": "olumlu", "v2": "olumsuz"}[s], n_cift=len(c),
                        p_dogru=c.p_dogru.mean(), ga_alt=lo, ga_ust=hi, p_yok=c.p_yok.mean(), p_karsi=c.p_karsi.mean()))
    t = pd.DataFrame(sat).round(3)
    t["yontem"] = pd.Categorical(t.yontem, ["tam"] + YONTEMLER)
    return _kaydet(t.sort_values(["yontem", "surum", "butce"]), "olumsuzluk_surum.csv")


# ---------------------------------------------------------------- Ş4: bütçeye göre ayrım kaybı
def kayip_butce(dosya="sonuclar/test.csv"):
    """Grup başına çift medyanı, her bütçe ayrı: ön kayıtlı ölçü (ayrım kaybı) ve tavansız ölçü (p_doğru düşüşü)."""
    g = on_islem(dosya)
    x = _baglam(g)
    sat, rng = [], np.random.default_rng(TOHUM)
    for y in YONTEMLER:
        for b in sorted(x[x.yontem == y].butce.unique()):
            kay = g["cift_ozet"](y, (b, b))
            dus = x[(x.yontem == y) & (x.butce == b)].groupby(["cift_id", "grup", "sablon_id"]).dusus.mean().reset_index()
            for olcu, tablo, col in [("ayrim_kaybi", kay, "kayip"), ("p_dogru_dususu", dus, "dusus")]:
                for gr in GRUPLAR:
                    c = tablo[tablo.grup == gr]
                    lo, hi = sablon_boot(c, col, np.median, rng)
                    sat.append(dict(yontem=y, olcu=olcu, grup=gr, butce=int(b), n_cift=len(c),
                                    medyan=c[col].median(), ga_alt=lo, ga_ust=hi))
    return _kaydet(pd.DataFrame(sat).round(3), "kayip_butce.csv")


# ---------------------------------------------------------------- Ş5: token haritası
def _token_kaydi():
    parcalar = []
    for ek, bolum in [("", "kesif"), ("_dogrulama", "dogrulama")]:
        kayit = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""])
                           for f in sorted(glob.glob(f"sonuclar/token_kayit{ek}/*.csv.gz"))], ignore_index=True)
        oz = pd.read_csv(f"sonuclar/token_ozellik{ek}.csv.gz", keep_default_na=False, na_values=[""])
        d = kayit.merge(oz, on=["belge_id", "belge_poz"], how="inner", validate="1:1")
        d["bolum"] = bolum
        parcalar.append(d)
    return pd.concat(parcalar, ignore_index=True)


def token_haritasi(butce=4096, kac=5, kelime_araligi=(8, 22), fark=0.15, haller=("yönelme", "ayrılma")):
    """Gerçek TBMM cümleleri (iğne yok), her token için üç yöntemin tutulma oranı (o token'ı tutan katman × kafa payı;
    < 0,5 ise 'atıldı', madencilik bölümüyle aynı tanım). Seçim: kökü SnapKV ve ExpectedAttention'da tutulup (>= 0,5)
    hal eki token'ı ikisinde de atılan (< 0,5), aradaki fark en az `fark` olan kelime sayısı en çok olan cümleler;
    eşitlikte sıradan (belge, konum). Yalnız `haller` (deneydeki -e / -den), sayılı satırlar (gündem listeleri) dışarıda.
    Çizen kişi `kac` aday cümleden birini seçer.
    Ayrıca token_haritasi_ozet.csv: bütün kayıtta bu desen ne kadar yaygın, tersi (kök atılıp ek tutulan) ne kadar."""
    d = _token_kaydi()
    s, e = f"snapkv_{butce}", f"expected_{butce}"
    d["metin"] = d.metin.fillna("")
    son = d.metin.str.strip().str[-1:].isin([".", "?", "!"])
    d["cumle"] = son.groupby(d.belge_id).transform(lambda v: v.shift(fill_value=False).cumsum())
    kel = d[d.tur == "kelime"]
    kok_t = kel[kel.kelime_ici_sira == 0].groupby(["belge_id", "kelime_no"])
    ek_t = kel[kel.hal_eki == 1].groupby(["belge_id", "kelime_no"])
    hal_turu = kel[kel.hal_eki == 1].groupby(["belge_id", "kelime_no"]).kelime_hal.first()
    # yaygınlık özeti: hal eki taşıyan her kelime, her yöntem ayrı
    oz = []
    for y in YONTEMLER:
        c = f"{y}_{butce}"
        ek_ = ek_t[c].max()
        k, x = kok_t[c].min().reindex(ek_.index) >= 0.5, ek_ >= 0.5
        oz.append(dict(yontem=y, butce=butce, hal_ekli_kelime=len(ek_), kok_tutuldu_ek_atildi=(k & ~x).mean(),
                       kok_atildi_ek_tutuldu=(~k & x).mean(), ikisi_tutuldu=(k & x).mean(), ikisi_atildi=(~k & ~x).mean()))
    _kaydet(pd.DataFrame(oz).round(3), "token_haritasi_ozet.csv")
    kok, ek = kok_t[[s, e]].min(), ek_t[[s, e]].max()
    kok = kok.reindex(ek.index)
    desen = (kok >= 0.5).all(axis=1) & (ek < 0.5).all(axis=1) & ((kok - ek) >= fark).all(axis=1)
    desen &= hal_turu.reindex(desen.index).isin(haller)
    desen = set(desen[desen].index)
    d["desen"] = [(b, k) in desen for b, k in zip(d.belge_id, d.kelime_no)]
    ozet = d.groupby(["belge_id", "cumle"]).agg(
        kelime=("kelime_no", "nunique"), desen=("desen", "any"), n_desen=("kelime_no", lambda v: 0),
        sayi=("metin", lambda m: m.str.contains(r"\d").mean()), bas=("belge_poz", "min"))
    ozet["n_desen"] = d[d.desen].groupby(["belge_id", "cumle"]).kelime_no.nunique().reindex(ozet.index).fillna(0)
    ozet = ozet[ozet.kelime.between(*kelime_araligi) & ozet.desen & (ozet.sayi == 0)]
    secilen = ozet.sort_values(["n_desen", "belge_id", "bas"], ascending=[False, True, True]).head(kac).index
    sat = []
    for no, (b, c) in enumerate(secilen, 1):
        v = d[(d.belge_id == b) & (d.cumle == c)]
        for _, r in v.iterrows():
            sat.append(dict(cumle_no=no, belge_id=b, belge_poz=r.belge_poz, token=r.metin, kelime=r.kelime,
                            kelime_ici_sira=r.kelime_ici_sira, hal=r.kelime_hal if r.hal_eki == 1 else "",
                            kok_tutuldu_ek_atildi=bool(r.desen),
                            **{f"{y}_{butce}": r[f"{y}_{butce}"] for y in YONTEMLER}))
    t = pd.DataFrame(sat)
    for y in YONTEMLER:
        t[f"{y}_tuttu"] = (t[f"{y}_{butce}"] >= 0.5).astype(int)
    return _kaydet(t, "token_haritasi.csv")


# ---------------------------------------------------------------- Ş6–Ş8: madencilik çıktıları (sonuclar/madencilik/)
def madencilik_kopya():
    """Ş6 ve Ş7 için madencilik tabloları aynen; Ş8 için küme profili uzun biçime çevrilir."""
    for ad in ["siniflandirma.csv", "onem.csv", "hal_atilma.csv"]:
        pd.read_csv(f"{MAD}/{ad}").to_csv(f"{CIKTI}/{ad}", index=False)
    p = pd.read_csv(f"{MAD}/kume_k3_profil.csv", index_col=0)
    bil = pd.read_csv(f"{MAD}/kume_k3_bilesim.csv").set_index("kume")
    uzun = p.stack().rename("deger").reset_index().rename(columns={"level_0": "ozellik", "level_1": "kume"})
    uzun[["yon", "yontem", "butce"]] = uzun.ozellik.str.extract(r"(karsiya|yoka)_(\w+?)_(\d+)")
    uzun["kume"] = uzun.kume.astype(int)
    t = uzun.pivot_table(index=["kume", "yontem", "butce"], columns="yon", values="deger").reset_index()
    t["butce"] = t.butce.astype(int)
    t["n_cift"] = t.kume.map(bil.sum(axis=1))
    t["en_cok_grup"] = t.kume.map(bil.idxmax(axis=1) + " " + bil.max(axis=1).astype(str) + "/" + bil.sum(axis=1).astype(str))
    t = t.rename(columns={"karsiya": "karsiya_kayma", "yoka": "yoka_kayma"})
    return _kaydet(t[["kume", "n_cift", "en_cok_grup", "yontem", "butce", "karsiya_kayma", "yoka_kayma"]], "kume_k3_profil.csv")


# ---------------------------------------------------------------- Ş9: müdahale merdiveni
BASAMAKLAR = [("hiçbir şey (taban)", "geri", ""), ("rastgele token geri", "geri", "+rastgele"),
              ("ek koruma kuralı", "koruma", "~ekli_fiil"), ("ayırt edici token geri", "geri", "+fark"),
              ("iğnenin tamamı geri", "geri", "+igne")]


def mudahale():
    """Bütün bütçelerde (2048–7168) çift medyanı ayrım kaybı, müdahaleye göre. Türkçe: geri.csv + koruma_yamali.csv (yamalı zeyrek, §32);
    İngilizce: ingilizce_geri.csv (koruma kuralı yalnız Türkçe). Taban iki dosyada aynıdır (aynı koşu kodu, aynı çiftler)."""
    kaynak = {("TR", "geri"): on_islem("sonuclar/geri.csv"), ("TR", "koruma"): on_islem("sonuclar/koruma_yamali.csv"),
              ("EN", "geri"): on_islem("sonuclar/ingilizce_geri.csv")}
    sat, rng = [], np.random.default_rng(TOHUM)
    for dil in ["TR", "EN"]:
        for sira, (ad, dosya, son) in enumerate(BASAMAKLAR, 1):
            if (dil, dosya) not in kaynak:
                continue
            for y in ["snapkv", "expected"]:
                c = kaynak[(dil, dosya)]["cift_ozet"](y + son, TUM)
                for gr in GRUPLAR:
                    v = c[c.grup == gr]
                    lo, hi = sablon_boot(v, "kayip", np.median, rng)
                    sat.append(dict(dil=dil, sira=sira, mudahale=ad, yontem=y, grup=gr, n_cift=len(v),
                                    medyan_kayip=v.kayip.median(), ga_alt=lo, ga_ust=hi))
    return _kaydet(pd.DataFrame(sat).round(3), "mudahale.csv")


# ---------------------------------------------------------------- Ş10: genelleme
def genelleme():
    """Dört kurulumda ön kayıtlı H-A1–H-A4 (test_analiz.py'nin kendi tablosu: etki, %95 GA, Holm p, karar).
    Llama'da K3 sonrası hal 4 çift kaldı (betimsel); ayrıca keşif satırı: K3 ayrım eşiği 0 (llama_kesif_esiksiz.py ile aynı)."""
    sat = []
    for kur, dosya in KURULUMLAR.items():
        r = on_islem(dosya)["ana"].assign(kurulum=kur, tur="ön kayıtlı")
        sat.append(r)
        if kur.startswith("Llama"):
            sat.append(on_islem(dosya, esik=0.0)["ana"].assign(kurulum=kur, tur="keşif: K3 ayrım eşiği 0"))
    t = pd.concat(sat, ignore_index=True)
    t[["n_1", "n_2"]] = t.n.astype(str).str.split("/", expand=True).reindex(columns=[0, 1])
    t = t[["kurulum", "tur", "hipotez", "yontem", "n_1", "n_2", "etki", "ga_alt", "ga_ust", "p_holm", "karar"]]
    return _kaydet(t.round({"etki": 3, "ga_alt": 3, "ga_ust": 3, "p_holm": 4}), "genelleme.csv")


# ---------------------------------------------------------------- tablolar T1–T7
def _md(t):
    t = t.astype(object).apply(lambda c: c.map(lambda v: "" if pd.isna(v) else str(v)))
    satir = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    satir += ["| " + " | ".join(r) + " |" for r in t.to_numpy()]
    return "\n".join(satir)


def t1_veri():
    """Veri özeti: kaynaklar ve eleme."""
    kay = []
    for ek, ad in [("", "token kaydı, keşif"), ("_dogrulama", "token kaydı, doğrulama")]:
        oz = pd.read_csv(f"sonuclar/token_ozellik{ek}.csv.gz", usecols=["belge_id", "tur"])
        kay.append(dict(veri=ad, belge=oz.belge_id.nunique(), satir=len(oz), satir_ne="token",
                        aciklama=f"iğnesiz TBMM metni; %{100 * (oz.tur == 'kelime').mean():.0f} kelime token'ı"))
    for kur, dosya in KURULUMLAR.items():
        h = pd.read_csv(dosya, low_memory=False, usecols=["cift_id", "belge_id", "yontem"])
        kay.append(dict(veri=f"iğne deneyi, {kur}", belge=h.belge_id.nunique(), satir=len(h), satir_ne="koşu",
                        aciklama=f"{h.cift_id.nunique()} çift, {h.yontem.nunique()} koşul; samanlık = doğrulama belgeleri"))
    dg = set(pd.read_csv("sonuclar/token_ozellik_dogrulama.csv.gz", usecols=["belge_id"]).belge_id)
    assert set(pd.read_csv(KURULUMLAR["Qwen3-8B, Türkçe"], usecols=["belge_id"]).belge_id.dropna()) <= dg
    kaynak = pd.DataFrame(kay)
    el = []
    for kur, dosya in KURULUMLAR.items():
        r = on_islem(dosya)["rapor"].reindex(GRUPLAR)
        el.append(pd.Series({AD[g]: f"{int(r.loc[g, 'cift'])} / {int(r.loc[g, 'cift_bas'])}" for g in GRUPLAR}, name=kur))
    eleme = pd.DataFrame(el).rename_axis("kurulum").reset_index()
    return kaynak, eleme


def _sablon_p(a, b=None, col="kayip", alt="greater"):
    """Şablon ortalamalarıyla p: iki grup Mann-Whitney, tek grup (fark) Wilcoxon."""
    sa = a.groupby("sablon_id")[col].mean()
    if b is None:
        return wilcoxon(sa, alternative=alt).pvalue
    return mannwhitneyu(sa, b.groupby("sablon_id")[col].mean(), alternative=alt).pvalue


def t2_hipotezler():
    """Ön kayıtlı hipotezler (Qwen3-8B, Türkçe): etki, GA, Holm p ve karar kendi betiklerinden aynen;
    şablon düzeyi p yeni (her şablon tek gözlem; aynı şablondan çiftlerin bağımsız olmadığı itirazına karşı)."""
    g = on_islem("sonuclar/test.csv")
    co, ana = g["cift_ozet"], g["ana"].copy()
    ps = []
    for _, r in ana.iterrows():
        c = co(r.yontem, ALT if r.hipotez == "H-A3" else UST)
        if r.hipotez in ("H-A1", "H-A2"):
            a = c[c.grup == ("hal" if r.hipotez == "H-A1" else "olumsuzluk")]
            ps.append(_sablon_p(a, c[c.grup == "kok"]))
        else:
            a = c[c.grup == ("olumsuzluk" if r.hipotez == "H-A3" else "hal")]
            ps.append(_sablon_p(a, col="d_egilim", alt="less" if r.hipotez == "H-A3" else "greater"))
    ana["p_sablon"] = ps
    ana["olcu"] = ana.hipotez.map({"H-A1": "hal − kök, ayrım kaybı medyanı (üst bütçe)",
                                   "H-A2": "olumsuzluk − kök, ayrım kaybı medyanı (üst bütçe)",
                                   "H-A3": "olumsuzlukta eğilim kayması medyanı (alt bütçe)",
                                   "H-A4": "halde eğilim kayması medyanı (üst bütçe)"})
    # H5 (geri yükleme) ve H6 (koruma): kilitli betiklerin r tablosu; şablon p eşli farkın şablon ortalamalarıyla
    gg = kilitli("analiz/geri_analiz.py", "sonuclar/geri.csv")
    gk = kilitli("analiz/koruma_test_analiz.py", "sonuclar/koruma_yamali.csv")  # yamalı zeyrek (§32)
    ek = []
    for kod, gr, ar, col, a, b, ad in [("H5-1", "hal", TUM, "kayip", "", "+fark", "taban − ayırt edici token geri, kayıp"),
                                       ("H5-2", "hal", TUM, "kayip", "+rastgele", "+fark", "rastgele − ayırt edici geri, kayıp"),
                                       ("H5-3", "olumsuzluk", ALT, "d_egilim", "+fark", "", "eğilim: ayırt edici geri − taban (alt)")]:
        for y in ["snapkv", "expected"]:
            A, Bq = gg["ozet"](y + a, ar, gr), gg["ozet"](y + b, ar, gr)
            o = A.index.intersection(Bq.index)
            f = pd.DataFrame({"f": A.loc[o, col] - Bq.loc[o, col], "sablon_id": A.loc[o, "sablon_id"]})
            r = gg["r"][(gg["r"].hipotez == kod) & (gg["r"].yontem == y)].iloc[0]
            assert abs(f.f.median() - r.etki) < 1e-9
            ek.append(dict(hipotez=kod, yontem=y, n=r.n, etki=r.etki, ga_alt=r.ga_alt, ga_ust=r.ga_ust, p=r.p,
                           p_holm=r.p_holm, karar=r.karar, p_sablon=_sablon_p(f, col="f"), olcu=ad))
    for y in ["snapkv", "expected"]:
        f, s = gk["esli"](y, y + "~ekli_fiil", TUM, "hal", "kayip")
        r = gk["r"][gk["r"].yontem == y].iloc[0]
        assert abs(f.median() - r.etki) < 1e-9
        ek.append(dict(hipotez="H6", yontem=y, n=r.n, etki=r.etki, ga_alt=r.ga_alt, ga_ust=r.ga_ust, p=r.p, p_holm=r.p_holm,
                       karar=r.karar, p_sablon=_sablon_p(pd.DataFrame({"f": f, "sablon_id": s}), col="f"),
                       olcu="hal: kayıp(taban) − kayıp(koruma kuralı), yamalı zeyrek (§32)"))
    t = pd.concat([ana, pd.DataFrame(ek)], ignore_index=True)
    t["yontem"] = t.yontem.map(AD)
    t["ga"] = [f"[{a:.3f}, {b:.3f}]" for a, b in zip(t.ga_alt, t.ga_ust)]
    t = t[["hipotez", "yontem", "olcu", "n", "etki", "ga", "p_holm", "p_sablon", "karar"]]
    return t.round({"etki": 3}).assign(p_holm=t.p_holm.map("{:.2g}".format), p_sablon=t.p_sablon.map("{:.2g}".format))


def t3_siniflandirma():
    s = pd.read_csv(f"{MAD}/siniflandirma.csv")
    s = s[s.model != "-"]                                   # taban (Dummy) satırları: AUC 0,5, tabloda başlıkta
    s["auc"] = [f"{a:.3f} [{lo:.3f}, {hi:.3f}]" for a, lo, hi in zip(s.dogrulama_auc, s.ga_alt, s.ga_ust)]
    t = s.pivot_table(index=["yontem", "set"], columns="model", values="auc", aggfunc="first").reset_index()
    t["yontem"] = pd.Categorical(t.yontem.map(AD), [AD[y] for y in YONTEMLER])
    t["set"] = pd.Categorical(t.set, ["konum", "+yüzey", "+biçimbilim"])
    t = t.sort_values(["yontem", "set"]).rename(columns={"lojistik": "lojistik regresyon (doğrulama AUC)",
                                                         "agac": "gradyan artırmalı ağaç (doğrulama AUC)"})
    return t


def t4_apriori(kac=4):
    sat = []
    for y in ["snapkv", "expected"]:
        k = pd.read_csv(f"{MAD}/kurallar_{y}_atildi.csv").head(kac)
        sat.append(pd.DataFrame({"yontem": AD[y], "kural (→ atıldı)": k.kosul, "destek": k.support.round(3),
                                 "keşif güveni": k.confidence.round(3), "doğrulama güveni": k.dogrulama_guven.round(3),
                                 "keşif kaldıracı": k.lift.round(2), "doğrulama kaldıracı": k.dogrulama_kaldirac.round(2)}))
    return pd.concat(sat, ignore_index=True)


def t5_aykiri():
    """Dosyada yalnız aykırı belgeler ve karşılaştırma için bütün belgelerin medyanı (son satır) var."""
    a = pd.read_csv(f"{MAD}/aykiri_belgeler.csv", index_col=0).rename_axis("belge").reset_index()
    a["belge"] = a.belge.replace({"MEDYAN": "(bütün belgelerin medyanı)"})
    a = a.fillna({"bolum": "", "iqr_aykiri_sutun": ""})
    return pd.DataFrame({"belge": a.belge, "bölüm": a.bolum, "Isolation Forest skoru": a.iso_skor.round(3).fillna(""),
                         "sayı payı": a.pay_sayi.round(3), "büyük harf payı": a.pay_buyuk_harf.round(3),
                         "IQR'a göre aykırı sütunlar": a.iqr_aykiri_sutun})


def t6_hata():
    h = pd.read_csv(f"{MAD}/hata_siniflandirma.csv")
    return pd.DataFrame({"hedef": h.hedef.map({"dogru_degil": "doğru değil", "karsi": "karşı (ters okuma)"}),
                         "özellik seti": h.set, "eğitim / test satırı": h.egitim_satir.astype(str) + " / " + h.test_satir.astype(str),
                         "testte pozitif oranı": h.test_pozitif.round(3), "PR-AUC": h.test_pr_auc.round(3),
                         "ROC-AUC": h.test_roc_auc.round(3)})


ADIMLAR = {1: "sütun isimleri", 2: "read_csv", 3: "head / tail", 4: "shape / size", 5: "info", 6: "unique", 7: "fillna",
           8: "describe", 9: "dropna", 10: "duplicated", 11: "isnull().sum()", 12: "aykırı değer", 13: "kategorik → sayısal (get_dummies)",
           14: "normalizasyon", 15: "doğruluk ölçüleri (karışıklık matrisi, doğruluk)", 16: "hiperparametre optimizasyonu"}


def t7_kontrol_listesi(defter="analiz/madencilik.ipynb"):
    """Ders kontrol listesinin 16 adımı: madencilik.ipynb'de etiketin ([A#]) geçtiği bölüm başlığı ve ilk kod hücresi
    (kodda etiket yoksa o bölümün ilk kod hücresi). Hücre numarası 1'den sayılır."""
    nb = json.load(open(defter, encoding="utf-8"))
    baslik, kod, bolum, ilk_kod = {}, {}, None, {}
    for i, c in enumerate(nb["cells"], 1):
        s = "".join(c["source"])
        m = re.search(r"^## (.+)$", s, re.M) if c["cell_type"] == "markdown" else None
        if m:
            bolum = re.sub(r"\s*\[A.*$", "", m.group(1)).strip()
            for a in re.findall(r"\[A(\d+)\]", m.group(1)):
                baslik.setdefault(int(a), bolum)
        if c["cell_type"] == "code":
            ilk_kod.setdefault(bolum, i)
            for a in re.findall(r"\[A(\d+)\]", s):
                kod.setdefault(int(a), (bolum, i))
    sat = []
    for k, ne in ADIMLAR.items():
        b = baslik.get(k) or kod.get(k, ("—", None))[0]
        sat.append(dict(adim=k, ne=ne, bolum=b, hucre=kod[k][1] if k in kod else ilk_kod.get(b, "—")))
    return pd.DataFrame(sat)


def tablolar():
    kaynak, eleme = t1_veri()
    parca = [("T1a. Veri kaynakları", kaynak), ("T1b. Eleme: kalan çift / başlangıç (iğnesiz eleme + K3)", eleme),
             ("T2. Ön kayıtlı hipotezler (Qwen3-8B, Türkçe). p_holm: ön kayıtlı test; p_sablon: her şablon tek gözlem, düzeltilmemiş, tek yönlü", t2_hipotezler()),
             ("T3. Token atılma sınıflandırması: doğrulama belgelerinde AUC [%95 GA, belge bootstrap]; taban (sabit tahmin) 0,5", t3_siniflandirma()),
             ("T4. Apriori: en güçlü kurallar, keşifte bulunup doğrulamada ölçülen", t4_apriori()),
             ("T5. Aykırı belgeler (Isolation Forest, %5)", t5_aykiri()),
             ("T6. Çift düzeyi hata sınıflandırması (test çiftleri)", t6_hata()),
             ("T7. Ders kontrol listesi ve madencilik.ipynb'deki yeri", t7_kontrol_listesi())]
    metin = ["# Rapor tabloları", "", "`analiz/rapor.ipynb` üretir; elle değiştirmeyin. Aynı tablolar `t*.csv` olarak da var (Word'e yapıştırmak için).", ""]
    for i, (baslik, t) in enumerate(parca):
        kod = baslik.split(".")[0].lower()
        t.to_csv(f"{CIKTI}/{kod}.csv", index=False)
        metin += [f"## {baslik}", "", _md(t), ""]
    open(f"{CIKTI}/tablolar.md", "w", encoding="utf-8").write("\n".join(metin))
    return dict(parca)


# ---------------------------------------------------------------- sonuclar/rapor/BENIOKU.md
SEKILLER = [
    ("Ş2", "cevap_turleri.csv", "Bütçeye göre cevap türleri, grup başına",
     "Her satır yöntem × grup × bütçe; dogru / yok / karsi / kararsiz oranları toplamı 1. butce 0 = tam önbellek. "
     "kararsiz: hiçbir seçenek 0,5'i geçmiyor. Yığılmış çubuk için."),
    ("Ş3", "olumsuzluk_surum.csv", "Olumlu ve olumsuz sürümde doğru cevabın olasılığı",
     "Olumsuzluk çiftleri. surum olumlu / olumsuz; p_dogru çift ortalaması, ga_alt–ga_ust şablon bootstrap %95 aralığı; "
     "p_yok ve p_karsi aynı satırda (olumlu sürüm çoğunlukla 'metinde yok'a kayıyor)."),
    ("Ş4", "kayip_butce.csv", "Hal, kök, olumsuzluk: bütçeye göre ayrım kaybı",
     "olcu = ayrim_kaybi (ön kayıtlı ölçü) ya da p_dogru_dususu (tavanı olmayan ölçü). medyan çift medyanı, "
     "ga_alt–ga_ust şablon bootstrap. İki ölçü alçak bütçede ayrışıyor: ikisini de göstermek dürüst olan."),
    ("Ş5", "token_haritasi.csv", "Token haritası: gerçek bir TBMM cümlesi",
     "5 aday cümle (cumle_no); her satır bir token. *_4096: o token'ı tutan katman × kafa payı, *_tuttu: >= 0,5. "
     "kok_tutuldu_ek_atildi işaretli kelimeler örnek. Yaygınlık token_haritasi_ozet.csv'de: SnapKV ve ExpectedAttention "
     "kelimeyi çoğunlukla bütün olarak tutuyor ya da atıyor, 'kök kalır ek gider' tersinden pek sık değil; Knorm'da çok sık."),
    ("Ş6", "siniflandirma.csv, onem.csv", "Sınıflandırma: özellik setleri ve aile önemi",
     "siniflandirma: doğrulama belgelerinde AUC ve %95 GA (set = konum / +yüzey / +biçimbilim, model = lojistik / agac). "
     "onem: aile karıştırılınca AUC düşüşü."),
    ("Ş7", "hal_atilma.csv", "Hal türüne göre atılma oranı, keşif ve doğrulama",
     "Hal eki token'ının 4096'da atılma oranı; keşif ve doğrulama belgeleri ayrı sütun."),
    ("Ş8", "kume_k3_profil.csv", "Küme profilleri (k = 3)",
     "Kümeler: k-means, 129 test çifti. karsiya_kayma / yoka_kayma: tam önbelleğe göre olasılık değişimi, yöntem × bütçe. "
     "en_cok_grup: kümede en kalabalık dilbilgisi grubu."),
    ("Ş9", "mudahale.csv", "Müdahale merdiveni",
     "sira 1–5: taban, rastgele token geri, ek koruma kuralı (yalnız Türkçe), ayırt edici token geri, iğnenin tamamı geri. "
     "medyan_kayip: bütün bütçelerde (2048–7168) çift medyanı ayrım kaybı; dil TR / EN."),
    ("Ş10", "genelleme.csv", "Genelleme: dört kurulumda etki ve güven aralığı",
     "Ön kayıtlı H-A1–H-A4 her kurulumun kendi analizinden (etki, %95 GA, Holm p, karar). Llama'da hal 4 çift kaldı: "
     "ön kayıtlı satırlar betimsel; 'keşif: K3 ayrım eşiği 0' satırları ayrıca."),
]


def benioku():
    metin = ["# sonuclar/rapor", "",
             "Rapor ve sunumdaki şekiller için çizime hazır sayılar. `analiz/rapor.ipynb` üretir, elle değiştirmeyin. "
             "Şekilleri Emre ve Mert çizer; buradaki dosyalar yalnız sayı. Tablolar (T1–T7) `tablolar.md` ve `t*.csv`.", "",
             "Ortak sözcükler: **grup** hal (-e/-den), kok, olumsuzluk. **butce** sıkıştırmadan sonra kalan token sayısı "
             "(bağlam ~8 000 token). **ayrım kaybı** iki sürümü ayırma gücünün ne kadarının gittiği (0 = hiç, 1 = tamamı). "
             "**GA** %95 güven aralığı, şablon bootstrap (aynı şablondan çiftler birlikte çekilir).", ""]
    for kod, dosya, ad, ne in SEKILLER:
        sut = []
        for f in dosya.split(", "):
            if os.path.exists(f"{CIKTI}/{f}"):
                sut.append(f"`{f}`: " + ", ".join(pd.read_csv(f"{CIKTI}/{f}", nrows=1).columns))
        metin += [f"## {kod}. {ad}", "", ne, "", *[f"- {x}" for x in sut], ""]
    open(f"{CIKTI}/BENIOKU.md", "w", encoding="utf-8").write("\n".join(metin))


# ---------------------------------------------------------------- yeniden üretim kontrolü
URETIM = [  # (kayıtlı çıktı, komutlar; birden çok komutun çıktısı arka arkaya yazılmıştı)
    ("test_analiz_cikti.txt", [["analiz/test_analiz.py", "sonuclar/test.csv"]]),
    ("llama_analiz_cikti.txt", [["analiz/llama_analiz_atla.py", "sonuclar/llama_test.csv"], "\n########## KEŞİF: ayrım eşiği 0\n",
                                ["analiz/llama_kesif_esiksiz.py", "sonuclar/llama_test.csv"]]),
    ("qwen4b_analiz_cikti.txt", [["analiz/llama_analiz_atla.py", "sonuclar/qwen4b_test.csv"]]),
    ("ingilizce_analiz_cikti.txt", [["analiz/ingilizce_analiz.py", "sonuclar/ingilizce_test.csv", "sonuclar/test.csv"]]),
    ("geri_analiz_cikti.txt", [["analiz/geri_analiz.py", "sonuclar/geri.csv"]]),
    ("ingilizce_geri_analiz_cikti.txt", [["analiz/geri_analiz.py", "sonuclar/ingilizce_geri.csv"]]),
    ("koruma_analiz_cikti.txt", [["analiz/koruma_analiz.py", "sonuclar/koruma_kesif.csv"]]),
    ("koruma_analiz2_cikti.txt", [["analiz/koruma_analiz.py", "sonuclar/koruma_kesif2.csv"]]),
    ("koruma_test_analiz_cikti.txt", [["analiz/koruma_test_analiz.py", "sonuclar/koruma_test.csv"]]),
    ("qwen4b_koruma_cikti.txt", [["analiz/koruma_test_analiz.py", "sonuclar/qwen4b_test.csv"]]),
    ("duyarlilik_tavan.txt", [["analiz/duyarlilik_tavan.py", "sonuclar/test.csv"]]),
    ("qwen4b_duyarlilik.txt", [["analiz/duyarlilik_tavan.py", "sonuclar/qwen4b_test.csv"]]),
    ("bolme_analiz_cikti.txt", [["analiz/bolme_analiz.py"]]),
]


def yeniden_uret():
    """Her analiz betiğini kendi verisiyle yeniden çalıştırır, çıktıyı sonuclar/'daki kayıtlı çıktıyla karşılaştırır.
    Kayıtlı dosyalara dokunmaz. madencilik.ipynb burada yok (CPU'da ~30 dk; kendi defterinde)."""
    import subprocess
    sat = []
    for cikti, komutlar in URETIM:
        yeni = ""
        for k in komutlar:
            if isinstance(k, str):
                yeni += k
                continue
            p = subprocess.run([sys.executable, *k], capture_output=True, text=True)
            if p.returncode:
                yeni = None
                hata = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "?"
                break
            yeni += p.stdout
        eski = open(f"sonuclar/{cikti}", encoding="utf-8").read()
        if yeni is None:
            sonuc = f"ÇALIŞMADI: {hata}"
        elif yeni == eski:
            sonuc = "aynı"
        elif sorted(yeni.splitlines()) == sorted(eski.splitlines()):
            sonuc = "aynı sayılar, satır sırası farklı"
        else:
            fark = [a for a, b in zip(yeni.splitlines(), eski.splitlines()) if a != b]
            sonuc = f"FARKLI (ilk fark: {fark[0][:60] if fark else 'uzunluk'})"
        sat.append(dict(cikti=f"sonuclar/{cikti}", betik=" + ".join(k[0].split("/")[-1] for k in komutlar if not isinstance(k, str)),
                        sonuc=sonuc))
    return pd.DataFrame(sat)
