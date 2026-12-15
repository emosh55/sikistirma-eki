# Güveni eşleşen kök çiftleriyle hal karşılaştırması (KEŞİF, ön kayıt dışı; 27 Kasım). Bağımsız inceleme B2, §29–§31.
# Soru: hal ekinin sıkıştırmada daha çok ayrım kaybetmesi (H-A1) hal ekinden mi, yoksa halin tam önbellekte bile
# düşük güvenle başlamasından mı? Yeni kök çiftleri (ana-kmin-*, tek harf farklı: kaleye/kuleye) halin güven aralığına
# iniyor ve token farkı halinkiyle aynı (§30). Bu betik koşudan ÖNCE yazıldı (§31'deki okuma kuralıyla birlikte).
#   Ana karşılaştırma: tam önbellekte ayrım_ham <= 16 olan çift-konumlarda, üst bütçede (5120–7168) göreli
#   yuvarlanmamış kayıp, hal > yeni kök mü? Şablon düzeyinde tek yönlü Mann–Whitney + şablon bootstrap GA.
#   Yan analizler: bütün aralık; yeni kök içinde düşük ve yüksek güven; regresyon (kayıp ~ grup + log ayrım_tam +
#   fark_tok, şablon kümeli SH); önceden seçilen 5 çift (betimsel).
# Çalıştır: python analiz/kokmin_sikistirma_analiz.py sonuclar/kokmin_sikistirma.csv sonuclar/tavan_ham.csv
import sys
import numpy as np
import pandas as pd
from scipy import stats

DOSYA = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/kokmin_sikistirma.csv"
ESKI = sys.argv[2] if len(sys.argv) > 2 else "sonuclar/tavan_ham.csv"
TARAMA, OZET, KONTROL = "sonuclar/kokmin_tarama.csv", "sonuclar/kokmin_tarama_ozet.csv", "veri/kokmin_kontrol.csv"
E, ESIK_AYRIM, ESIK_IGNESIZ, UST_GUVEN = 1e-4, 4.4, 0.9, 16.0
UST = (5120, 7168)
YONTEMLER = ["snapkv", "expected"]
B, TOHUM = 2000, 0
ANAHTAR = ["cift_id", "surum", "konum", "yontem", "butce"]
pd.set_option("display.width", 200)


def oku(yol):
    d = pd.read_csv(yol, low_memory=False)
    d["butce"] = d.butce.fillna(0)
    d["konum"] = d.konum.fillna("")
    d["surum"] = d.surum.fillna("")
    return d


yeni, eski = oku(DOSYA), oku(ESKI)

# --- 0. Yeniden üretim: yeni koşunun tam önbellek satırları taramayla aynı mı?
tr = oku(TARAMA)
m = yeni[yeni.yontem == "tam"].merge(tr[tr.yontem == "tam"], on=ANAHTAR, suffixes=("", "_t"))
print(f"=== {DOSYA}\nYeniden üretim: {len(m)} tam önbellek satırı taramayla eşleşti; en büyük p_doğru farkı "
      f"{(m.p_dogru - m.p_dogru_t).abs().max():.4f} (0 olmalı)")

# Doğallık kontrolü (Emre): kokmin_kontrol.csv'de dogal_mi == H olan çiftler çıkarılır.
k = pd.read_csv(KONTROL, encoding="utf-8-sig")
dogal_degil = set(k[k.dogal_mi.astype(str).str.strip().str.upper() == "H"].cift_id)
if k.dogal_mi.isna().all():
    print("UYARI: doğallık kontrolü işlenmemiş (dogal_mi boş), bütün çiftler kullanılıyor")
print(f"Doğal değil diye çıkarılan yeni kök çifti: {len(dogal_degil)} {sorted(dogal_degil)}")
yeni = yeni[~yeni.cift_id.isin(dogal_degil)]
secilen = set(pd.read_csv(OZET).query("secildi").cift_id) - dogal_degil

d = pd.concat([yeni, eski[~eski.cift_id.str.startswith("ana-kmin")]], ignore_index=True)
d["grup"] = np.select([d.cift_id.str.startswith("ana-kmin"), d.ek_turu == "e/den", d.kategori == "olumsuzluk",
                       d.kategori == "kok"], ["yeni_kok", "hal", "olumsuzluk", "kok"], "diger")

# --- Ön işleme: tavan_ham_analiz.py ile aynı (iğnesiz eleme, K3, yuvarlanmamış ayrım)
ig = d[d.yontem == "ignesiz"]
cikan = set(ig[ig[["p_dogru", "p_karsi"]].max(axis=1) > ESIK_IGNESIZ].cift_id)
d = d[(d.yontem != "ignesiz") & ~d.cift_id.isin(cikan) & d.grup.isin(["hal", "yeni_kok", "kok", "olumsuzluk"])].copy()
for c in ["lp_dogru", "lp_karsi", "fark_tok", "fark_tutulan"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
alt = np.nanmin(d[["lp_dogru", "lp_karsi"]].to_numpy())
d[["lp_dogru", "lp_karsi"]] = d[["lp_dogru", "lp_karsi"]].fillna(alt)
v1 = d.surum == "v1"
ps0, ps1 = np.where(v1, d.p_dogru, d.p_karsi), np.where(v1, d.p_karsi, d.p_dogru)
d["L"] = np.log((ps0 + E) / (ps1 + E))
d["L_ham"] = np.where(v1, d.lp_dogru - d.lp_karsi, d.lp_karsi - d.lp_dogru)
tam = d[d.yontem == "tam"]
d = d.merge(tam[(tam.cevap == "dogru") & (tam[["p_dogru", "p_karsi", "p_yok"]].max(axis=1) >= 0.5)][["cift_id", "surum", "konum"]], on=["cift_id", "surum", "konum"])   # K3 (1)
w = d.pivot_table(index=["cift_id", "grup", "sablon_id", "konum", "yontem", "butce"], columns="surum",
                  values=["L", "L_ham", "fark_tok", "fark_tutulan"]).dropna(subset=[("L", "v1"), ("L", "v2")]).reset_index()
w.columns = ["_".join(c).strip("_") for c in w.columns]
w["ayrim"], w["ayrim_ham"] = w.L_v1 - w.L_v2, w.L_ham_v1 - w.L_ham_v2
w["fark_tok"] = (w.fark_tok_v1 + w.fark_tok_v2) / 2
w["fark_tutulan"] = (w.fark_tutulan_v1 + w.fark_tutulan_v2) / 2
t = w[w.yontem == "tam"][["cift_id", "konum", "ayrim", "ayrim_ham"]].rename(columns={"ayrim": "ayrim_tam", "ayrim_ham": "ayrim_ham_tam"})
w = w.merge(t, on=["cift_id", "konum"])
w = w[w.ayrim_tam >= ESIK_AYRIM].copy()                                       # K3 (2)
w["kayip_ham"] = 1 - w.ayrim_ham / w.ayrim_ham_tam
w["esli"] = w.ayrim_ham_tam <= UST_GUVEN                                       # halin güven aralığı

# --- 1. Tam önbellekte güven ve token farkı, grup başına (çift-konum)
tv = w[w.yontem == "tam"]
print("\n=== Tam önbellek (K3'ten geçen çift-konumlar): yuvarlanmamış ayrım ve fark token'ı")
for g, x in tv.groupby("grup"):
    e_ = x[x.esli]
    print(f"{g:11s} çift-konum {len(x):3d} (çift {x.cift_id.nunique():2d}, şablon {x.sablon_id.nunique():2d})  ayrım medyan "
          f"{x.ayrim_ham_tam.median():5.1f}  fark_tok {x.fark_tok.mean():.2f}  |  ayrım <= 16: çift-konum {len(e_):3d} "
          f"(çift {e_.cift_id.nunique():2d}, şablon {e_.sablon_id.nunique():2d}), ayrım medyan {e_.ayrim_ham_tam.median():5.1f}, "
          f"fark_tok {e_.fark_tok.mean():.2f}")


# --- 2. Ana karşılaştırma: hal > yeni kök mü? (eşleşen aralık) + bütün aralık ve eski kök bağlam için
def ust(x):
    """Üst bütçe, çift başına ortalama (önce bütçe ve konum üstünden)."""
    x = x[x.yontem.isin(YONTEMLER) & x.butce.between(*UST)]
    return x.groupby(["yontem", "cift_id", "grup", "sablon_id"])[["kayip_ham", "ayrim_ham_tam", "fark_tok"]].mean().reset_index()


def boot_fark(a, b, rng):
    ka = [v.kayip_ham.to_numpy() for _, v in a.groupby("sablon_id")]
    kb = [v.kayip_ham.to_numpy() for _, v in b.groupby("sablon_id")]
    out = [np.median(np.concatenate([ka[i] for i in rng.integers(0, len(ka), len(ka))])) -
           np.median(np.concatenate([kb[i] for i in rng.integers(0, len(kb), len(kb))])) for _ in range(B)]
    return np.percentile(out, [2.5, 97.5])


def karsilastir(baslik, veri, ciftler):
    rng = np.random.default_rng(TOHUM)
    c = ust(veri)
    sat = []
    for y in YONTEMLER:
        cy = c[c.yontem == y]
        for g1, g2 in ciftler:
            a, b = cy[cy.grup == g1], cy[cy.grup == g2]
            if len(a) < 3 or len(b) < 3:
                continue
            ga = boot_fark(a, b, rng)
            sa, sb = a.groupby("sablon_id").kayip_ham.mean(), b.groupby("sablon_id").kayip_ham.mean()
            sat.append(dict(yontem=y, karsilastirma=f"{g1} > {g2}", n_cift=f"{len(a)}/{len(b)}", n_sablon=f"{len(sa)}/{len(sb)}",
                            guven_medyan=f"{a.ayrim_ham_tam.median():.1f}/{b.ayrim_ham_tam.median():.1f}",
                            medyan_1=a.kayip_ham.median(), medyan_2=b.kayip_ham.median(),
                            fark=a.kayip_ham.median() - b.kayip_ham.median(), ga_alt=ga[0], ga_ust=ga[1],
                            p_cift=stats.mannwhitneyu(a.kayip_ham, b.kayip_ham, alternative="greater").pvalue,
                            p_sablon=stats.mannwhitneyu(sa, sb, alternative="greater").pvalue))
    print(f"\n=== {baslik}")
    print(pd.DataFrame(sat).round(3).to_string(index=False, formatters={"p_cift": "{:.2g}".format, "p_sablon": "{:.2g}".format}))


karsilastir("ANA: eşleşen aralık (tam önbellekte ayrım <= 16), göreli kayıp, üst bütçe", w[w.esli],
            [("hal", "yeni_kok"), ("hal", "kok")])
karsilastir("Bütün aralık (K3'ten geçen her çift-konum), göreli kayıp, üst bütçe", w,
            [("hal", "yeni_kok"), ("hal", "kok"), ("yeni_kok", "kok")])

# --- 3. Yeni kök içinde: düşük güvenle başlayanlar daha mı çok kaybediyor?
print("\n=== Yeni kök içinde güven ve kayıp (üst bütçe, çift-konum)")
for y in YONTEMLER:
    x = w[(w.grup == "yeni_kok") & (w.yontem == y) & w.butce.between(*UST)]
    x = x.groupby(["cift_id", "konum", "esli"])[["kayip_ham", "ayrim_ham_tam"]].mean().reset_index()
    r = stats.spearmanr(x.ayrim_ham_tam, x.kayip_ham)
    md = x.groupby("esli").kayip_ham.median()
    print(f"{y:9s} n={len(x):3d}  Spearman ρ(ayrım_tam, kayıp) {r.statistic:+.2f} (p {r.pvalue:.2g})  |  kayıp medyanı: "
          f"ayrım <= 16 {md.get(True, np.nan):.3f}, ayrım > 16 {md.get(False, np.nan):.3f}")


# --- 4. Regresyon: kayıp ~ grup + log(ayrım_tam) + fark_tok, çift-konum düzeyi, şablon kümeli SH (CR1)
def ols_kumeli(y, X, kume):
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    beta = XtXi @ X.T @ y
    u = y - X @ beta
    G = pd.Series(kume).astype("category").cat.codes.to_numpy()
    ng = G.max() + 1
    S = np.zeros((p, p))
    for g in range(ng):
        s = X[G == g].T @ u[G == g]
        S += np.outer(s, s)
    V = XtXi @ S @ XtXi * ng / (ng - 1) * (n - 1) / (n - p)
    se = np.sqrt(np.diag(V))
    pv = 2 * stats.t.sf(np.abs(beta / se), ng - 1)
    return beta, se, pv, ng


print("\n=== Regresyon (keşif): göreli kayıp ~ grup (temel: yeni_kok) [+ log ayrım_tam + fark_tok]; üst bütçe, "
      "çift-konum; şablon kümeli SH")
for y in YONTEMLER:
    x = w[(w.yontem == y) & w.butce.between(*UST)]
    x = x.groupby(["cift_id", "konum", "grup", "sablon_id"])[["kayip_ham", "ayrim_ham_tam", "fark_tok"]].mean().reset_index()
    x = x.dropna(subset=["fark_tok"])   # birkaç olumsuzluk çiftinde v1'de fark token'ı yok (yalnız ekleme): iki modelde de dışarıda
    grp = [g for g in ["hal", "kok", "olumsuzluk"] if (x.grup == g).any()]
    for ek in [False, True]:
        cols = {"sabit": np.ones(len(x))} | {g: (x.grup == g).astype(float) for g in grp}
        if ek:
            cols |= {"log_ayrim_tam": np.log(x.ayrim_ham_tam.clip(lower=0.1)), "fark_tok": x.fark_tok}
        X = pd.DataFrame(cols)
        b, se, pv, ng = ols_kumeli(x.kayip_ham, X, x.sablon_id)
        txt = "  ".join(f"{c} {bi:+.3f} (SH {si:.3f}, p {pi:.2g})" for c, bi, si, pi in zip(X.columns, b, se, pv) if c != "sabit")
        print(f"{y:9s} {'+güven,token' if ek else 'yalnız grup ':12s} n={len(x)} şablon={ng}  {txt}")

# --- 5. Mekanizma: fark token'larının ne kadarı tutuluyor? (üst bütçe, çift-konum medyanı)
print("\n=== fark_tutulan (fark token'larından önbellekte kalan oran), üst bütçe, medyan")
x = w[w.yontem.isin(YONTEMLER) & w.butce.between(*UST)]
print(x.groupby(["yontem", "grup", "esli"]).fark_tutulan.median().unstack().round(3).rename(
    columns={True: "ayrım <= 16", False: "ayrım > 16"}).to_string())

# --- 6. Önceden seçilen çiftler (§30 ölçütü), betimsel
print(f"\n=== Önceden seçilen {len(secilen)} çift (§30), betimsel: göreli kayıp medyanı, üst bütçe")
c = ust(w)
for y in YONTEMLER:
    s = c[(c.yontem == y) & c.cift_id.isin(secilen)]
    h = c[(c.yontem == y) & (c.grup == "hal")]
    print(f"{y:9s} seçilen n={len(s)} medyan {s.kayip_ham.median():.3f} (çift başına: "
          f"{', '.join(f'{i[-3:]} {v:.2f}' for i, v in zip(s.cift_id, s.kayip_ham))})  |  hal n={len(h)} medyan {h.kayip_ham.median():.3f}")
