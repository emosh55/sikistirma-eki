# Keşif (ön kayıtlı değil): normal / morfem / minimal bölme karşılaştırması, test çiftleri (hal eki + olumsuzluk, "değil" hariç).
# Çalıştır: python analiz/bolme_analiz.py
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
E = 1e-4
b = pd.read_csv("sonuclar/test_bolme.csv", low_memory=False)
n = pd.read_csv("sonuclar/test.csv", low_memory=False)
n = n[n.cift_id.isin(b.cift_id.unique()) & n.yontem.isin(["tam", "snapkv", "expected"])]
d = pd.concat([n, b], ignore_index=True)
d["grup"] = np.where(d.ek_turu == "e/den", "hal_eden", np.where(d.kategori == "olumsuzluk", "olumsuzluk", "hal_yakin"))
d["butce"] = d.butce.fillna(0)
ps0 = np.where(d.surum == "v1", d.p_dogru, d.p_karsi); ps1 = np.where(d.surum == "v1", d.p_karsi, d.p_dogru)
d["L"] = np.log((ps0 + E) / (ps1 + E))

print("=== Tam önbellek: doğru oranı ve ayrım medyanı (bölme × grup)")
t = d[d.yontem == "tam"]
print(t.groupby(["grup", "bolme"]).apply(lambda x: pd.Series({"dogru": (x.cevap == "dogru").mean(), "p_karsi": x.p_karsi.mean()}), include_groups=False).round(3).unstack().to_string())

# K3 her bölmede kendi tam önbelleğine göre
ok = t[(t.cevap == "dogru") & (t[["p_dogru", "p_karsi", "p_yok"]].max(axis=1) >= 0.5)][["cift_id", "surum", "konum", "bolme"]]
d = d.merge(ok, on=["cift_id", "surum", "konum", "bolme"])
w = d.pivot_table(index=["cift_id", "grup", "konum", "bolme", "yontem", "butce"], columns="surum", values="L").dropna().reset_index()
w["ayrim"], w["egilim"] = w.v1 - w.v2, (w.v1 + w.v2) / 2
tm = w[w.yontem == "tam"][["cift_id", "konum", "bolme", "ayrim", "egilim"]].rename(columns={"ayrim": "ayrim_tam", "egilim": "egilim_tam"})
w = w.merge(tm, on=["cift_id", "konum", "bolme"])
print("\n=== Tam önbellek ayrım medyanı (K3 öncesi 4,4 eşiği uygulanmadan)")
print(w[w.yontem == "tam"].groupby(["grup", "bolme"]).ayrim_tam.median().round(1).unstack().to_string())
w = w[w.ayrim_tam >= 4.4]
w["kayip"] = 1 - w.ayrim / w.ayrim_tam
w["d_egilim"] = w.egilim - w.egilim_tam
for ad, ar in [("üst", (5120, 7168)), ("alt", (2048, 4096))]:
    print(f"\n=== {ad} bütçe: çift başına medyan kayıp / eğilim kayması")
    c = w[w.butce.between(*ar)].groupby(["cift_id", "grup", "bolme", "yontem"])[["kayip", "d_egilim"]].mean().reset_index()
    print(c.groupby(["yontem", "grup", "bolme"])[["kayip", "d_egilim"]].median().round(2).unstack().to_string())
    # eşli karşılaştırma: aynı çift, normal vs morfem / minimal
    p = c.pivot_table(index=["cift_id", "grup", "yontem"], columns="bolme", values="kayip").dropna().reset_index()
    for y in ["snapkv", "expected"]:
        for g in ["hal_eden", "olumsuzluk"]:
            x = p[(p.yontem == y) & (p.grup == g)]
            for bb in ["morfem", "minimal"]:
                if len(x) > 5:
                    fark = x[bb] - x["normal"]
                    print(f"  {y:8} {g:10} {bb:7}-normal: medyan {fark.median():+.2f}, n={len(x)}, Wilcoxon p={wilcoxon(fark).pvalue:.3g}")

print("\n=== Ek / fark token'larının tutulma oranı (SnapKV + Expected, üst bütçe)")
s = d[d.yontem.isin(["snapkv", "expected"]) & (d.butce >= 5120)]
print(s.groupby(["yontem", "bolme"])[["igne_tutulan", "kelime_tutulan", "ek_tutulan", "fark_tutulan", "fark_tam_tutulan"]].mean().round(3).to_string())
print("\n=== Cevap türü, üst bütçe")
print(pd.crosstab([s.yontem, s.grup, s.bolme], s.cevap, normalize="index").round(3).to_string())
