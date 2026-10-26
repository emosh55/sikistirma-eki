"""Token–ek eşlemesi: kritik kelimenin her token'ına kök / ek / karışık etiketi verir ve çiftin iki sürümünü karşılaştırır.

Örnek:
    python deney/token_ek.py --ciftler veri/pilot_ciftler.jsonl --cikti veri/token_ek.csv

Sütunlar:
    tokenler, etiketler  kritik kelimenin token'ları ve her birinin etiketi (kok, ek, karisik; olumlu sürümde ek "yok")
    ek_ayri              kritik kısım tek başına token'lara düşüyor mu (karışık token yok)
    fark_v1, fark_v2     iki sürümde birbirinden farklı olan token'lar
    govde_ayni           kritik kısmın dışındaki token'lar iki sürümde aynı mı bölünüyor
                         (ek kategorilerinde kritik kısımdan önceki token'lar, kök kategorisinde sonrakiler)
    parca_farki          kritik kelimenin token sayısı farkı (v2 - v1)
"""

import argparse
import csv
import json
from collections import defaultdict

from transformers import AutoTokenizer


def kelime_araligi(cumle, k0):
    bas = cumle.rfind(" ", 0, k0) + 1
    son = cumle.find(" ", k0)
    son = len(cumle) if son == -1 else son
    return bas, son if cumle[son - 1] != "." else son - 1


def tokenle(tok, cumle):
    # Samanlıkta iğneden önce bir boşluk var; token'lar o hâliyle bölünsün
    enc = tok(" " + cumle, add_special_tokens=False, return_offsets_mapping=True)
    return [(tok.convert_tokens_to_string([t]), b - 1, s - 1)
            for t, (b, s) in zip(tok.convert_ids_to_tokens(enc["input_ids"]), enc["offset_mapping"])]


def etiketle(tokenler, kelime, kritik, kategori):
    ic, dis = ("kok", "ek") if kategori == "kok" else ("ek", "kok")
    sonuc = []
    for metin, b, s in tokenler:
        if s <= kelime[0] or b >= kelime[1]:
            continue
        b, s = max(b, kelime[0]), min(s, kelime[1])
        if kritik is None:
            sonuc.append((metin, "kok"))
            continue
        ortak = max(0, min(s, kritik[1]) - max(b, kritik[0]))
        sonuc.append((metin, ic if ortak == s - b else dis if ortak == 0 else "karisik"))
    return sonuc


def fark(t1, t2):
    m1, m2 = [t[0] for t in t1], [t[0] for t in t2]
    p = 0
    while p < min(len(m1), len(m2)) and m1[p] == m2[p]:
        p += 1
    s = 0
    while s < min(len(m1), len(m2)) - p and m1[-1 - s] == m2[-1 - s]:
        s += 1
    return t1[p:len(t1) - s], t2[p:len(t2) - s]


def govde(tokenler, kelime, kritik, kategori):
    """Kritik kısma değmeyen, kelime içindeki token'lar: ek kategorilerinde öncesi, kökte sonrası."""
    ic = [(m, b, s) for m, b, s in tokenler if s > kelime[0] and b < kelime[1]]
    if kategori == "kok":
        return [m for m, b, s in ic if b >= kritik[1]]
    return [m for m, b, s in ic if s <= kritik[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ciftler", default="veri/pilot_ciftler.jsonl")
    ap.add_argument("--cikti", default="veri/token_ek.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ciftler = defaultdict(dict)
    for s in open(args.ciftler, encoding="utf-8"):
        if s.strip():
            r = json.loads(s)
            ciftler[r["cift_id"]][r["surum"]] = r

    satirlar = []
    for cid, c in ciftler.items():
        v1, v2 = c["v1"], c["v2"]
        t1, t2 = tokenle(tok, v1["igne"]), tokenle(tok, v2["igne"])
        # Olumlu sürümde kritik aralık yok: kelimeyi v2'deki kelimenin sırasından bul
        ref = v2["kritik_aralik"]
        sira = v2["igne"][:ref[0]].count(" ")
        kelimeler = {}
        for ad, r in (("v1", v1), ("v2", v2)):
            ka = r["kritik_aralik"]
            if ka:
                kelimeler[ad] = kelime_araligi(r["igne"], ka[0])
            else:
                bas = sum(len(w) + 1 for w in r["igne"].split(" ")[:sira])
                kelimeler[ad] = kelime_araligi(r["igne"], bas)
        f1, f2 = fark(t1, t2)
        # Olumlu sürümde ek yok: gövdeyi v2'nin kritik başlangıcına denk gelen yere kadar al
        k2 = v2["kritik_aralik"]
        k1 = v1["kritik_aralik"] or [kelimeler["v1"][0] + (k2[0] - kelimeler["v2"][0])] * 2
        govde_ayni = govde(t1, kelimeler["v1"], k1, v1["kategori"]) == govde(t2, kelimeler["v2"], k2, v2["kategori"])
        parca = {ad: sum(1 for _, b, s in t if s > kelimeler[ad][0] and b < kelimeler[ad][1]) for ad, t in (("v1", t1), ("v2", t2))}
        for ad, r, t in (("v1", v1, t1), ("v2", v2, t2)):
            et = etiketle(t, kelimeler[ad], r["kritik_aralik"], r["kategori"])
            satirlar.append({
                "cift_id": cid, "surum": ad, "kategori": r["kategori"],
                "kelime": r["igne"][kelimeler[ad][0]:kelimeler[ad][1]],
                "tokenler": "|".join(m for m, _ in et),
                "etiketler": "|".join(e for _, e in et) + ("" if r["kritik_aralik"] else " (ek yok)"),
                "ek_ayri": "" if not r["kritik_aralik"] else int(all(e != "karisik" for _, e in et)),
                "fark_v1": "|".join(m for m, _, _ in f1), "fark_v2": "|".join(m for m, _, _ in f2),
                "govde_ayni": int(govde_ayni), "parca_farki": parca["v2"] - parca["v1"],
            })

    with open(args.cikti, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)

    for r in satirlar:
        print(f"{r['cift_id']} {r['surum']} {r['kelime']:<16} {r['tokenler']:<28} {r['etiketler']:<28} "
              f"ek_ayri={r['ek_ayri'] if r['ek_ayri'] != '' else '-'} govde_ayni={r['govde_ayni']} parca_farki={r['parca_farki']}")
    cift = [r for r in satirlar if r["surum"] == "v2"]
    print(f"\n{sum(r['govde_ayni'] for r in cift)}/{len(cift)} çiftte gövde aynı bölünüyor; "
          f"{sum(r['ek_ayri'] == 1 for r in cift)}/{len(cift)} çiftte v2'nin kritik kısmı ayrı token'da")


if __name__ == "__main__":
    main()
