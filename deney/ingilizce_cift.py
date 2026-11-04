"""İngilizce test çiftlerini üretir: Türkçe test çiftlerinin (veri/ana_ciftler_taslak.jsonl) İngilizce karşılığı.

Kaynak: veri/ingilizce_ciftler.xlsx (EN Cümle 1 = v1, EN Cümle 2 = v2) + veri/ingilizce_ek_kok.csv (3 Kasım'da
eklenen 6 kök çifti, xlsx'te yoktu). Türkçe satırın bütün bilgisi (cift_id, kategori, ek türü, ses, sürüm, etiket)
aynen kalır; değişen: iğne cümlesi, seçenekler (iki cümlenin farklı olan kelimeleri), dil = "en", belge.

Seçenekler: iki cümlenin kelime düzeyinde farklı kısmı ("to" / "from", "the head office" değil "head office" /
"branch"). Bir taraf boşsa ("" / "not") iki tarafa sağdaki kelime eklenir ("accepted" / "not accepted").
Seçenek cümlede ilk kez farklı kısmın başladığı yerde geçmiyorsa ("to" -> "motor") soldaki kelime eklenir.

Belge: her Türkçe belge sırayla bir İngilizce belgeye eşlenir (aynı belgeyi paylaşan çiftler İngilizcede de paylaşır).
İngilizce belgeler (en-00 ... en-47): deney/ingilizce_samanlik.py yazar, liste veri/en_belgeler.csv.

Çalıştır:  python deney/ingilizce_cift.py   (repo kökünden; GPU gerekmez)
"""
import csv
import json
import re
import sys

KAYNAK = "veri/ana_ciftler_taslak.jsonl"
XLSX = "veri/ingilizce_ciftler.xlsx"
EK = "veri/ingilizce_ek_kok.csv"
CIKTI = "veri/ingilizce_ciftler_test.jsonl"
KELIME = re.compile(r"\w+|[^\w\s]")


def kelimeler(s):
    return [(m.group(), m.start(), m.end()) for m in KELIME.finditer(s)]


def secenek_bul(a, b):
    """İki cümlenin farklı kısmı: (a'daki seçenek, b'deki seçenek, a'da başlangıç, b'de başlangıç)."""
    ka, kb = kelimeler(a), kelimeler(b)
    n = min(len(ka), len(kb))
    bas = 0
    while bas < n and ka[bas][0] == kb[bas][0]:
        bas += 1
    son = 0
    while son < n - bas and ka[-1 - son][0] == kb[-1 - son][0]:
        son += 1
    ia, ja = bas, len(ka) - son          # a'da farklı kelimeler [ia, ja)
    ib, jb = bas, len(kb) - son
    if ia == ja or ib == jb:             # bir taraf boş: sağdaki kelimeyi ekle (yoksa soldakini)
        if ja < len(ka) and ka[ja][0].isalnum():
            ja, jb = ja + 1, jb + 1
        else:
            ia, ib = ia - 1, ib - 1
    while True:
        sa, sb = a[ka[ia][1]:ka[ja - 1][2]], b[kb[ib][1]:kb[jb - 1][2]]
        bas_a, bas_b = ka[ia][1], kb[ib][1]
        # ana.py seçeneği igne.index(...) ile bulur: kendi cümlesinde ilk geçişi farklı kısmın başı olmalı
        if a.index(sa) == bas_a and b.index(sb) == bas_b:
            return sa, sb, bas_a, bas_b
        if ia == 0:
            raise ValueError(f"seçenek bulunamadı: {a!r} / {b!r}")
        ia, ib = ia - 1, ib - 1


def ingilizce_cumleler():
    import openpyxl
    sayfa = openpyxl.load_workbook(XLSX, read_only=True)["Çiftler"]
    satirlar = list(sayfa.iter_rows(values_only=True))
    bas = list(satirlar[0])
    i_c, i_1, i_2 = bas.index("Çift"), bas.index("EN Cümle 1"), bas.index("EN Cümle 2")
    i_t1, i_t2 = bas.index("TR Cümle 1"), bas.index("TR Cümle 2")
    en = {r[i_c]: (r[i_1], r[i_2], r[i_t1], r[i_t2]) for r in satirlar[1:] if r[i_c]}
    with open(EK, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["cift_id"] in en:
                raise ValueError(f"{r['cift_id']} hem xlsx'te hem {EK}'de")
            en[r["cift_id"]] = (r["en_1"], r["en_2"], r["tr_1"], r["tr_2"])
    return en


def main():
    tr = [json.loads(l) for l in open(KAYNAK, encoding="utf-8")]
    tr = [x for x in tr if x["bolum"] == "test"]
    en = ingilizce_cumleler()
    tr_belgeler = sorted({x["belge_id"] for x in tr})
    esle = {b: f"en-{i:02d}" for i, b in enumerate(tr_belgeler)}   # metinleri: deney/ingilizce_samanlik.py

    cikti, sorun = [], []
    surumler = {(x["cift_id"], x["surum"]): x for x in tr}
    for x in tr:
        cid = x["cift_id"]
        if cid not in en or not en[cid][0] or not en[cid][1]:
            sorun.append(f"{cid}: İngilizce karşılık yok")
            continue
        e1, e2, t1, t2 = (s.strip() for s in en[cid])
        if (t1 if x["surum"] == "v1" else t2) != x["igne"].strip():
            sorun.append(f"{cid} {x['surum']}: xlsx'teki Türkçe cümle jsonl'dekinden farklı")
            continue
        s1, s2, b1, b2 = secenek_bul(e1, e2)
        # Türkçede secenekler[0] hangi sürümdeyse İngilizcede de o
        v1, v2 = surumler[(cid, "v1")], surumler[(cid, "v2")]
        ilk_v1 = x["secenekler"][0] == v1["dogru"]
        assert x["secenekler"][ilk_v1 is False] in (v1["dogru"], v2["dogru"])
        secenekler = [s1, s2] if ilk_v1 else [s2, s1]
        igne, dogru, bas = (e1, s1, b1) if x["surum"] == "v1" else (e2, s2, b2)
        y = {k: v for k, v in x.items() if k not in ("samanlik", "kritik_aralik", "govde")}
        y.update(dil="en", igne=igne, dogru=dogru, secenekler=secenekler, belge_id=esle[x["belge_id"]],
                 tr_belge_id=x["belge_id"], tr_igne=x["igne"], kritik_aralik=[bas, bas + len(dogru)],
                 soru=f"Is it '{secenekler[0]}' or '{secenekler[1]}'?")
        cikti.append(y)

    if sorun:
        print("\n".join(sorun))
        sys.exit("sorunlu satır var, dosya yazılmadı")
    with open(CIKTI, "w", encoding="utf-8") as f:
        for y in cikti:
            f.write(json.dumps(y, ensure_ascii=False) + "\n")
    print(f"{CIKTI}: {len(cikti)} satır, {len({y['cift_id'] for y in cikti})} çift, "
          f"{len({y['belge_id'] for y in cikti})} belge")


if __name__ == "__main__":
    main()
