"""Şablonlardan ana deney çiftlerini üretir (GPU gerekmez).

Girdi: veri/sablon_taslak.jsonl (elle yazılan şablonlar). Ekleri kod üretir: ünlü uyumu, kaynaştırma (-ya/-ye),
ünsüz benzeşmesi (-dan/-tan), olumsuzluk ve zaman ekleri. Böylece yazım hatası olmaz ve ses değişkenleri dengeli
dağılır. Üretilen her kelime zeyrek ile çözümlenip beklenen ekin (Dat, Abl, Loc, Neg, Past...) gerçekten orada
olduğu denetlenir.

Çıktılar:
    veri/ana_ciftler_taslak.jsonl   deney biçimi (dongu / uc_secenek / ana.py ile aynı alanlar + ek_turu, govde, ses)
    veri/sablon_kontrol.csv         gözden geçirme tablosu: her çift bir satır, dogal_mi ve not sütunları boş

Şablonlar önce eğitim / geliştirme / test olarak ayrılır (README H3, sızıntı önlemi); bir şablonun bütün çiftleri
aynı bölümde kalır. Belge ataması (--belge-ata) Korkut'ta yapılır: seçenek kelimeleri samanlıkta geçmeyen bir
belge seçilir.

Örnek:
    python deney/cift_uret.py
    python deney/cift_uret.py --belge-ata     (Korkut'ta; tokenizer ve veri/ham gerekir)
"""

import argparse
import csv
import json
import logging
import random
import re
from collections import Counter, defaultdict

UNLU = "aeıioöuü"
KALIN = "aıou"
SERT = "fstkçşhp"
DORTLU = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}
# Sonu p/ç/t/k olup ünlüyle başlayan ek alınca yumuşamayan çok heceli kelimeler (elle doğrulandı)
YUMUSAMAZ = {"otopark", "şirket", "devlet"}
# zeyrek beklenen ek kimlikleri; demet = seçeneklerden biri yeter (zeyrek olumlu geleceği yalnız sıfat-fiil, FutPart, çözüyor)
ZAMAN = {"di/medi": "Past", "mis/memis": "Narr", "ecek/meyecek": ("Fut", "FutPart"), "iyor/miyor": "Prog1",
         "ir/mez": "Aor"}
HAL_ID = {"e": "Dat", "de": "Loc", "den": "Abl"}


def kucuk(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def son_unlu(w):
    return next(c for c in reversed(kucuk(w)) if c in UNLU)


def A(w):
    return "a" if son_unlu(w) in KALIN else "e"


def I(w):
    return DORTLU[son_unlu(w)]


# ---------------------------------------------------------------- biçimbilim


def hal_eki(isim, ek):
    """isim + hal eki (e: yönelme, de: bulunma, den: ayrılma). Çok kelimeliyse son kelime çekimlenir."""
    son = kucuk(isim.split()[-1])
    if son[-1] in "pçtk" and ek == "e" and sum(c in UNLU for c in son) > 1 and son not in YUMUSAMAZ:
        raise ValueError(f"{isim}: ünsüz yumuşaması olabilir, elle kontrol et")
    if ek == "e":
        return isim + ("y" if son[-1] in UNLU else "") + A(son)
    return isim + ("t" if son[-1] in SERT else "d") + A(son) + ("n" if ek == "den" else "")


def fiil_cekim(kok, ek_turu, olumsuz):
    """Ünsüzle biten (edilgen) fiil kökü + zaman eki, 3. tekil. kok çok kelimeli olabilir ("kabul edil")."""
    a, i = A(kok), I(kok)
    if ek_turu == "di/medi":
        return kok + ("m" + a + "d" + DORTLU[a] if olumsuz else "d" + i)
    if ek_turu == "mis/memis":
        return kok + ("m" + a + "m" + DORTLU[a] + "ş" if olumsuz else "m" + i + "ş")
    if ek_turu == "ecek/meyecek":
        return kok + ("m" + a + "y" + a + "c" + a + "k" if olumsuz else a + "c" + a + "k")
    if ek_turu == "iyor/miyor":
        return kok + ("m" if olumsuz else "") + i + "yor"
    if ek_turu == "ir/mez":
        return kok + ("m" + a + "z" if olumsuz else i + "r")
    raise ValueError(ek_turu)


def soru_eki(w):
    return "m" + DORTLU[son_unlu(w)]


# ---------------------------------------------------------------- çift üretimi


def cift_kur(s, d):
    """Döndürür: (v1 iğne, v2 iğne, soru, w1, w2, govde, kontrol listesi [(kelime, beklenen zeyrek ekleri)])."""
    k, et = s["kategori"], s["ek_turu"]
    if k == "hal_eki":
        e1, e2 = et.split("/")
        govde = d["yer"]
        # w1/w2 verilirse ek elle yazılmıştır (iyelikli doğal cümleler: binasına/binasından; B8, §34); zeyrek yine denetler
        w1, w2 = d.get("w1") or hal_eki(govde, e1), d.get("w2") or hal_eki(govde, e2)
        alanlar = ({**d, "yer": w1}, {**d, "yer": w2})
        yer = "{yer}"
        kontrol = [(w1, [HAL_ID[e1]]), (w2, [HAL_ID[e2]])]
    elif k == "olumsuzluk":
        govde = s["kok"]
        if et == "degil":
            w1, w2 = govde, govde + " değil"
            kontrol = []
        else:
            w1, w2 = fiil_cekim(govde, et, False), fiil_cekim(govde, et, True)
            kontrol = [(w1, [ZAMAN[et]]), (w2, ["Neg", ZAMAN[et]])]
        alanlar = ({**d, "yuklem": w1}, {**d, "yuklem": w2})
        yer = "{yuklem}"
    elif k == "yokluk_eki":
        govde = s["isim"]
        w1, w2 = govde + "l" + I(govde), govde + "s" + I(govde) + "z"
        alanlar = ({**d, "isim": w1}, {**d, "isim": w2})
        yer = "{isim}"
        kontrol = [(w1, ["With"]), (w2, ["Without"])]
    elif k == "kok":
        # Kök kontrolü: iki sürüm aynı ekle, farklı kelimeyle ayrılır. isim: ortak hal eki (s["ek"]);
        # fiil: ortak zaman (görülen geçmiş, olumlu). govde boş: ayrışan kısım kelimenin tamamı.
        govde = ""
        if et == "isim":
            w1, w2 = hal_eki(d["yer1"], s["ek"]), hal_eki(d["yer2"], s["ek"])
            alanlar = ({**d, "yer": w1}, {**d, "yer": w2})
            yer = "{yer}"
            kontrol = [(w1, [HAL_ID[s["ek"]]]), (w2, [HAL_ID[s["ek"]]])]
        else:
            w1, w2 = fiil_cekim(d["kok1"], "di/medi", False), fiil_cekim(d["kok2"], "di/medi", False)
            alanlar = ({**d, "yuklem": w1}, {**d, "yuklem": w2})
            yer = "{yuklem}"
            kontrol = [(w, ["Past"]) for w in (w1, w2) if " " not in w]
    else:
        raise ValueError(k)
    v1, v2 = s["kalip"].format(**alanlar[0]), s["kalip"].format(**alanlar[1])
    # Soru: iğne cümlesi, kritik kelimeden sonra soru eki; sonunda ", <öbür seçenek> mı?"
    on, arka = s["kalip"].rstrip(".").split(yer)
    on, arka = on.format(**d), arka.format(**d)
    soru = f"{on}{w1} {soru_eki(w1)}{arka}, {w2} {soru_eki(w2)}?"
    return v1, v2, soru, w1, w2, govde, kontrol


class Denetci:
    """zeyrek ile kelimenin beklenen ekleri taşıyan bir çözümlemesi var mı?"""

    def __init__(self):
        logging.disable(logging.CRITICAL)
        try:
            import zeyrek
            from ozellik import zeyrek_yama   # zeyrek durum hatası (27 Kasım)
            zeyrek_yama()
            self.an = zeyrek.MorphAnalyzer().analyzer
        except ImportError:
            self.an = None
            print("zeyrek yok: biçimbilim denetimi atlanıyor (pip install zeyrek)")

    def __call__(self, kelime, beklenen):
        if self.an is None:
            return ""
        w = kucuk(kelime.split()[-1])
        cozumler = self.an.analyze(w)
        for c in cozumler:
            idler = [m.id_ for m, _ in c.morphemes]
            if all(any(x in idler for x in (b if isinstance(b, tuple) else (b,))) for b in beklenen):
                return "tamam"
        return "UYUMSUZ: " + (" / ".join("+".join(m.id_ for m, _ in c.morphemes) for c in cozumler[:3])
                              or "çözümleme yok")


# Parti başına (test, geliştirme) payı. 1. partinin eğitim + geliştirme sonuçları görüldü (K3 ön izleme), bölmesi
# sabit kalmalı: parti 1 önce ve aynı rastgele sırayla bölünür. 2. parti (yeni -e/-den şablonları) test gücü için.
PAYLAR = {1: (0.2, 0.2), 2: (0.5, 0.25), 3: (1.0, 0.0)}  # 3. parti: test gücü için ek -e/-den şablonları, hepsi test


def bolumle(sablonlar, seed):
    """Şablonları (parti, kategori, ek türü, fiil yönü) grubu içinde eğitim / geliştirme / test olarak ayırır
    (parti 1: ~%60/20/20, parti 2: ~%25/25/50)."""
    rng = random.Random(seed)
    gruplar = defaultdict(list)
    for s in sablonlar:
        gruplar[(s.get("parti", 1), s["kategori"], s["ek_turu"], s.get("fiil_yonu", ""))].append(s["sablon_id"])
    bolum = {}
    for anahtar, ids in sorted(gruplar.items()):
        p_test, p_gel = PAYLAR[anahtar[0]]
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        n_test = n if p_test >= 1 else max(1, round(p_test * n)) if n >= 3 else 0
        n_gel = max(1, round(p_gel * n)) if n >= 3 else 0
        for j, i in enumerate(ids):
            bolum[i] = "test" if j < n_test else "gelistirme" if j < n_test + n_gel else "egitim"
    return bolum


def belge_ata(ciftler, havuzlar, model, baglam, seed):
    """Her çifte, iki seçenek kelimesinin ve gövdenin samanlıkta (ilk `baglam` token) geçmediği bir belge atar.
    Belgeler dengeli kullanılır (en az kullanılan uygun belge).

    havuzlar: {bolum: (kunye, samanlik_deseni)}. Belge bölmesi (GPT değerlendirmesi, 2 Kasım): eğitim ve geliştirme
    çiftleri keşif belgelerine (TBMM 28/2-3), test çiftleri doğrulama belgelerine (27/5, 28/4) gider. Böylece test hem
    yeni şablonda hem yeni belgede ölçülür. Seçilen dosya yolu çiftin `samanlik` alanına yazılır."""
    import pandas as pd
    from transformers import AutoTokenizer
    from dongu import samanlik_oku

    tok = AutoTokenizer.from_pretrained(model)
    gecer = lambda w, m: re.search(rf"(?<!\w){re.escape(kucuk(w))}(?!\w)", m) is not None
    rng = random.Random(seed)
    yuklu = {}
    for bolum, (kunye, desen) in havuzlar.items():
        if (kunye, desen) not in yuklu:
            k = pd.read_csv(kunye)
            yollar = {b: desen.format(belge_id=b) for b in sorted(k[k["dahil"] == True]["belge_id"])}
            yuklu[(kunye, desen)] = (yollar, {b: kucuk(samanlik_oku(tok, y, baglam)) for b, y in yollar.items()})
    kullanim = Counter()
    for c in ciftler:
        yollar, metin = yuklu[havuzlar[c["bolum"]]]
        belgeler = sorted(yollar)
        aranan = [w for w in (*c["secenekler"], c["govde"], *c.get("kokler", [])) if w]
        uygun = [b for b in belgeler if not any(gecer(w, metin[b]) for w in aranan)]
        if not uygun:
            uygun = [b for b in belgeler if not any(gecer(w, metin[b]) for w in c["secenekler"])]
            c["belge_notu"] = "gövde samanlıkta geçiyor"
        rng.shuffle(uygun)
        b = min(uygun, key=lambda x: kullanim[x])
        kullanim[b] += 1
        c["belge_id"], c["samanlik"] = b, yollar[b]
    for bolum in sorted(havuzlar):
        bs = Counter(c["belge_id"] for c in ciftler if c["bolum"] == bolum)
        if not bs:          # bu bölümde çift yok (ör. yalnız test şablonları)
            continue
        print(f"belge ataması, {bolum}: {sum(bs.values())} çift, {len(bs)} belge, belge başına en çok {max(bs.values())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sablonlar", default="veri/sablon_taslak.jsonl")
    ap.add_argument("--cikti", default="veri/ana_ciftler_taslak.jsonl")
    ap.add_argument("--kontrol", default="veri/sablon_kontrol.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--belge-ata", action="store_true")
    ap.add_argument("--kunye", default="veri/tbmm_kunye.csv")
    ap.add_argument("--samanlik", default="veri/ham/{belge_id}.txt")
    ap.add_argument("--test-kunye", default="veri/dogrulama_kunye.csv")
    ap.add_argument("--test-samanlik", default="veri/dogrulama/ham/{belge_id}.txt")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--baglam", type=int, default=8000)
    args = ap.parse_args()

    sablonlar = [json.loads(s) for s in open(args.sablonlar, encoding="utf-8") if s.strip()]
    bolum = bolumle(sablonlar, args.seed)
    denet = Denetci()
    ciftler, kontrol = [], []
    sayac = Counter()
    for s in sablonlar:
        on_ek = s["sablon_id"].split("-s")[0]
        for d in s["degiskenler"]:
            sayac[on_ek] += 1
            cid = f"{on_ek}-{sayac[on_ek]:03d}"
            v1, v2, soru, w1, w2, govde, kont = cift_kur(s, d)
            assert v1.count(w1) == 1 and v2.count(w2) == 1, (v1, v2)
            assert v1.replace(w1, "#") == v2.replace(w2, "#"), "iki sürüm yalnız kritik kelimede ayrılmalı"
            zey = [denet(w, b) for w, b in kont]
            durum = "tamam" if all(z == "tamam" for z in zey) else "; ".join(z for z in zey if z != "tamam") or "-"
            ortak = {"cift_id": cid, "sablon_id": s["sablon_id"], "kategori": s["kategori"], "ek_turu": s["ek_turu"],
                     "fiil_yonu": s.get("fiil_yonu", ""), "soru": soru, "secenekler": [w1, w2], "govde": govde,
                     "bolum": bolum[s["sablon_id"]], "dil": "tr"}
            if k_kok := [d[x] for x in ("yer1", "yer2") if x in d]:
                ortak["kokler"] = k_kok  # belge seçiminde yalın kök de aranır
            c = {**ortak, "belge_id": ""}
            if d.get("cikar"):
                c["cikar"] = d["cikar"]  # yazılmaz; kimlik ve belge sırası değişmesin diye listede kalır
            ciftler.append(c)
            for surum, igne, w, etiket in (("v1", v1, w1, 1), ("v2", v2, w2, 0)):
                j = igne.index(w)
                c[surum] = {"surum": surum, "igne": igne, "dogru": w, "etiket": etiket,
                            "kritik_aralik": [j + len(govde), j + len(w)], "ses": w[len(govde):]}
            kontrol.append({"cift_id": cid, "sablon_id": s["sablon_id"], "kategori": s["kategori"],
                            "ek_turu": s["ek_turu"], "fiil_yonu": s.get("fiil_yonu", ""), "bolum": ortak["bolum"],
                            "v1": v1, "v2": v2, "soru": soru, "ses_v1": c["v1"]["ses"], "ses_v2": c["v2"]["ses"],
                            "zeyrek": durum, "dogal_mi": "", "not": d.get("cikar") or s.get("not", "")})

    if args.belge_ata:
        kesif, test = (args.kunye, args.samanlik), (args.test_kunye, args.test_samanlik)
        belge_ata(ciftler, {"egitim": kesif, "gelistirme": kesif, "test": test}, args.model, args.baglam, args.seed)

    cikan = [c for c in ciftler if c.get("cikar")]
    ciftler = [c for c in ciftler if not c.get("cikar")]
    with open(args.cikti, "w", encoding="utf-8") as f:
        for c in ciftler:
            ortak = {k: v for k, v in c.items() if k not in ("v1", "v2")}
            for surum in ("v1", "v2"):
                f.write(json.dumps({**ortak, **c[surum]}, ensure_ascii=False) + "\n")
    with open(args.kontrol, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kontrol[0]))
        w.writeheader()
        w.writerows(kontrol)

    print(f"{len(sablonlar)} şablon, {len(ciftler)} çift -> {args.cikti}, {args.kontrol}")
    print(f"doğallık gözden geçirmesiyle çıkarılan: {len(cikan)} çift", Counter(c["ek_turu"] for c in cikan))
    print("kategori:", dict(Counter(c["kategori"] for c in ciftler)))
    print("bölüm:", dict(Counter((c["kategori"], c["bolum"]) for c in ciftler)))
    print("ek türü:", dict(Counter(c["ek_turu"] for c in ciftler)))
    print("ses (v1/v2):", dict(Counter(f"{c['v1']['ses']}/{c['v2']['ses']}" for c in ciftler)))
    sorunlu = [k for k in kontrol if k["zeyrek"] not in ("tamam", "-")]
    print(f"zeyrek denetimi: {len(kontrol) - len(sorunlu)}/{len(kontrol)} tamam")
    for k in sorunlu:
        print("  ", k["cift_id"], k["v1"], "|", k["v2"], "->", k["zeyrek"])


if __name__ == "__main__":
    main()
