# B8: H6 koruma kuralı doğal (TBMM'den alınmış) iğne cümleleriyle (KEŞİF, ön kayıt dışı; 27 Kasım, §34).
# Soru: ekli_fiil kuralının hal kaybını azaltması iğnelerin kısa şablon biçiminden mi geliyor ({özne} {yer+ek} {fiil}:
# kural iğnenin çoğunu koruyor)? Doğal cümlelerde kural iğnenin yalnız bir kısmını işaretler. Kazanç sürüyorsa kural
# şablona göre biçilmiş değildir. Bu betik koşudan ÖNCE yazıldı; okuma kuralı notlarda (§34).
# Ön işleme test_analiz.py ile aynı (iğnesiz eleme, K3, kayıp = 1 − ayrım/ayrım_tam; yuvarlanmış ölçü, H6 ile aynı),
# yanında yuvarlanmamış ölçü (lp). Karşılaştırma: aynı koşudaki şablon hal çiftleri (koruma_yamali.csv, §32).
# Çalıştır: python analiz/dogal_koruma_analiz.py sonuclar/dogal_koruma.csv sonuclar/koruma_yamali.csv
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_arg = [a for a in sys.argv[1:] if not a.startswith("--")]
DOSYA = _arg[0] if len(_arg) > 0 else "sonuclar/dogal_koruma.csv"
SABLON = _arg[1] if len(_arg) > 1 else "sonuclar/koruma_yamali.csv"
KAPSAM = "sonuclar/dogal_koruma_kapsam.csv"
E, ESIK_AYRIM, ESIK_IGNESIZ = 1e-4, 4.4, 0.9
TUM, UST, ALT = (2048, 7168), (5120, 7168), (2048, 4096)
YONTEMLER, KURALLAR = ["snapkv", "expected"], ["ekli_fiil", "rastgele"]
B, TOHUM = 2000, 0
pd.set_option("display.width", 200)


def hazirla(yol, kume):
    d = pd.read_csv(yol, low_memory=False)
    d = d[(d.kategori == "hal_eki") & (d.ek_turu == "e/den")]
    d = d[~d.yontem.str.contains("~") | d.yontem.str.endswith(tuple("~" + k for k in KURALLAR))].copy()
    d["butce"] = d.butce.fillna(0)
    d["konum"] = d.konum.fillna("")
    d["kume"] = kume
    return d


dg = hazirla(DOSYA, "dogal")
print(f"=== {DOSYA}: {dg.cift_id.nunique()} doğal çift, {len(dg)} satır")
# Doğal olmayan çiftler şablon dosyasında "cikar" ile işaretlenir (veri/sablon_dogal.jsonl). Koşu 42 çiftin hepsiyle
# yapıldı (işaretler koşudan sonra geldi, 13 Aralık), bu yüzden burada sablon_id ile çıkarılır. --hepsi: çıkarma yok.
import json
if "--hepsi" not in sys.argv:
    _cikar = {j["sablon_id"] for j in map(json.loads, open("veri/sablon_dogal.jsonl", encoding="utf-8")) if j.get("cikar")}
    dg = dg[~dg.sablon_id.isin(_cikar)].copy()
    print(f"Doğallık kontrolünde H (çıkarıldı): {len(_cikar)} şablon; kalan {dg.cift_id.nunique()} doğal çift")
sb = hazirla(SABLON, "sablon")
d = pd.concat([dg, sb], ignore_index=True)

ig = d[d.yontem == "ignesiz"]
cikan = set(ig[ig[["p_dogru", "p_karsi"]].max(axis=1) > ESIK_IGNESIZ].cift_id)
print(f"İğnesiz elemede çıkan: doğal {len(cikan & set(dg.cift_id))}, şablon {len(cikan & set(sb.cift_id))}")
d = d[(d.yontem != "ignesiz") & ~d.cift_id.isin(cikan)].copy()
for c in ["lp_dogru", "lp_karsi"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d[["lp_dogru", "lp_karsi"]] = d[["lp_dogru", "lp_karsi"]].fillna(np.nanmin(d[["lp_dogru", "lp_karsi"]].to_numpy()))
v1 = d.surum == "v1"
ps0, ps1 = np.where(v1, d.p_dogru, d.p_karsi), np.where(v1, d.p_karsi, d.p_dogru)
d["L"] = np.log((ps0 + E) / (ps1 + E))
d["L_ham"] = np.where(v1, d.lp_dogru - d.lp_karsi, d.lp_karsi - d.lp_dogru)
tam = d[d.yontem == "tam"]
d = d.merge(tam[(tam.cevap == "dogru") & (tam[["p_dogru", "p_karsi", "p_yok"]].max(axis=1) >= 0.5)][["cift_id", "surum", "konum"]], on=["cift_id", "surum", "konum"])     # K3 (1)
w = d.pivot_table(index=["cift_id", "kume", "sablon_id", "konum", "yontem", "butce"], columns="surum",
                  values=["L", "L_ham"]).dropna().reset_index()
w.columns = ["_".join(c).strip("_") for c in w.columns]
w["ayrim"], w["ayrim_ham"] = w.L_v1 - w.L_v2, w.L_ham_v1 - w.L_ham_v2
t = w[w.yontem == "tam"][["cift_id", "konum", "ayrim", "ayrim_ham"]].rename(columns={"ayrim": "ayrim_tam", "ayrim_ham": "ayrim_ham_tam"})
w = w.merge(t, on=["cift_id", "konum"])
w = w[w.ayrim_tam >= ESIK_AYRIM].copy()                                                                    # K3 (2)
w["kayip"] = 1 - w.ayrim / w.ayrim_tam
w["kayip_ham"] = 1 - w.ayrim_ham / w.ayrim_ham_tam

# --- 1. Kaç çift kaldı, tam önbellekte ne kadar emin?
tv = w[w.yontem == "tam"]
print("\n=== K3'ten geçen (en az bir konumda) ve tam önbellek ayrımı (çift-konum medyanı)")
for g, x in tv.groupby("kume"):
    print(f"{g:7s} çift {x.cift_id.nunique():3d}, şablon {x.sablon_id.nunique():3d}, çift-konum {len(x):3d}; ayrım medyanı "
          f"{x.ayrim_tam.median():.1f} (yuvarlanmamış {x.ayrim_ham_tam.median():.1f})")


def ozet(yontem, aralik, kume, col):
    x = w[(w.yontem == yontem) & w.butce.between(*aralik) & (w.kume == kume)]
    return x.groupby(["cift_id", "sablon_id"])[col].mean()


def boot(f, sablon, rng):
    kume = [v.to_numpy() for _, v in f.groupby(sablon)]
    out = [np.median(np.concatenate([kume[i] for i in rng.integers(0, len(kume), len(kume))])) for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


def p2(x):
    return wilcoxon(x).pvalue if len(x) > 5 and np.abs(x).sum() else np.nan


# --- 2. Ana: kayıp(taban) − kayıp(ekli_fiil) > 0 = kural kaybı azaltıyor; yanında rastgele − ekli_fiil (kural rastgeleden iyi mi)
for col, ad in [("kayip", "yuvarlanmış ölçü (H6 ile aynı)"), ("kayip_ham", "yuvarlanmamış ölçü")]:
    rng = np.random.default_rng(TOHUM)
    sat = []
    for y in YONTEMLER:
        for kume in ["dogal", "sablon"]:
            for a, b, adi in [(y, f"{y}~ekli_fiil", "taban − ekli_fiil"), (f"{y}~rastgele", f"{y}~ekli_fiil", "rastgele − ekli_fiil"),
                              (y, f"{y}~rastgele", "taban − rastgele")]:
                A, Bq = ozet(a, TUM, kume, col), ozet(b, TUM, kume, col)
                o = A.index.intersection(Bq.index)
                if len(o) < 3:
                    continue
                f = (A.loc[o] - Bq.loc[o]).reset_index()
                ga = boot(f[col], f.sablon_id, rng)
                sat.append(dict(yontem=y, kume=kume, karsilastirma=adi, n=len(o), medyan=f[col].median(), ga_alt=ga[0],
                                ga_ust=ga[1], p=p2(f[col]), taban_kayip=A.loc[o].median() if adi.startswith("taban") else np.nan))
    print(f"\n=== Kayıp farkları, bütün bütçeler (2048–7168), çift başına; {ad}. > 0 ise soldaki daha çok kaybediyor")
    print(pd.DataFrame(sat).round(3).to_string(index=False, formatters={"p": "{:.2g}".format}))

# --- 3. Üst ve alt bütçe ayrı (betimsel)
print("\n=== Betimsel: kural kayıp azalması (taban − ekli_fiil), çift medyanı, yuvarlanmış ölçü")
for y in YONTEMLER:
    for kume in ["dogal", "sablon"]:
        s = []
        for ad, ar in [("üst", UST), ("alt", ALT)]:
            A, Bq = ozet(y, ar, kume, "kayip"), ozet(f"{y}~ekli_fiil", ar, kume, "kayip")
            o = A.index.intersection(Bq.index)
            s.append(f"{ad} {np.median(A.loc[o] - Bq.loc[o]) if len(o) else np.nan:+.3f} (taban {A.loc[o].median() if len(o) else np.nan:.2f})")
        print(f"{y:9s} {kume:7s} " + "  |  ".join(s))

# --- 4. Kuralın iğnenin ne kadarını işaretlediği (notebook'un 4. hücresi yazar)
if os.path.exists(KAPSAM):
    k = pd.read_csv(KAPSAM)
    print("\n=== Kuralın işaretlediği iğne token'ı oranı (medyan [çeyrekler]) ve bağlamın tamamında oran")
    for g, x in k.groupby("kume"):
        q = x.igne_oran.quantile([0.25, 0.5, 0.75]).round(2).tolist()
        print(f"{g:7s} n={len(x):3d}  iğne token'ı {x.igne_tok.median():.0f}, kuralın işaretlediği iğne oranı {q[1]} [{q[0]}; {q[2]}], "
              f"kritik kelime işaretli %{100 * x.kritik_isaretli.mean():.0f}, bağlamda oran {x.baglam_oran.median():.3f}")
