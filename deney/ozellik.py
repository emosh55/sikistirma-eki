"""Token düzeyi biçimbilim özellikleri (GPU gerekmez).

Girdi: sonuclar/token_kayit/*.csv.gz (token_kayit.py çıktısı). Belge metni token'lardan geri kurulur.
Her kelime zeyrek (Zemberek'in Python sürümü) ile çözümlenir; her token'a, kapladığı karakterlerin
kökte mi ekte mi olduğu ve hangi eklere denk geldiği yazılır.

Çıktı: sonuclar/token_ozellik.csv.gz, anahtar (belge_id, belge_poz). Tutulma oranları bu dosyada yok;
analizde token_kayit ile birleştirilir.

Sınırlılık: zeyrek bağlamdan anlam ayrımı yapmaz; birden çok çözümleme varsa en az ekli olan alınır
(eşitlikte olumsuzluksuz, sonra isim-fiilli çözümleme, sonra ilki; n_analiz kaydedilir).

Örnek:
    pip install zeyrek
    python deney/ozellik.py
"""

import argparse
import glob
import logging
import re
from collections import Counter

import pandas as pd

KELIME = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
HAL = {"Dat": "yönelme", "Abl": "ayrılma", "Loc": "bulunma", "Acc": "belirtme", "Gen": "ilgi", "Ins": "araç"}
ZAMAN = {"Past", "Narr", "Fut", "Prog1", "Prog2", "Aor", "Pres", "Cond", "Opt", "Desr", "Neces", "Imp"}
IYELIK = {"P1sg", "P2sg", "P3sg", "P1pl", "P2pl", "P3pl"}


def kucuk(w):
    return w.replace("I", "ı").replace("İ", "i").lower()


def metni_kur(d):
    """Token'ların (kar_bas, kar_son, metin) bilgisinden belge metnini geri kurar."""
    harf = {}
    for kb, ks, m in zip(d["kar_bas"], d["kar_son"], d["metin"]):
        for i, c in enumerate(m[: ks - kb]):
            harf.setdefault(kb + i, c)
    n = max(harf) + 1 if harf else 0
    return "".join(harf.get(i, " ") for i in range(n))


def zeyrek_yama():
    """zeyrek 0.1.3'teki durum hatasını düzeltir (27 Kasım, analiz/tekrar_kontrol2.ipynb).

    SearchPath.initial kök geçişinin ses özellikleri kümesini kopyalamadan yola veriyor; çözümleme sırasında bu küme
    değiştiriliyor (add/discard) ve sözlükteki kök kalıcı olarak bozuluyor. Ayrıca lru_cache'li
    calculate_phonetic_attributes değiştirilebilir bir küme döndürüyor. Sonuç: aynı kelime, önce hangi kelimelerin
    çözümlendiğine göre farklı (çoğu zaman boş) çözümleniyor. 30 000 kelimelik denemede yamasız 18 kelimenin 10'u
    bozuldu, yamalı hiçbiri. MorphAnalyzer kurulmadan önce çağrılmalı; birden çok çağrı zararsız."""
    import functools
    from zeyrek import attributes, morphotactics, rulebasedanalyzer
    if getattr(attributes, "_yamali", False):
        return
    saf = attributes.calculate_phonetic_attributes.__wrapped__
    onb = functools.lru_cache(maxsize=4096)(lambda w, p=None: frozenset(saf(w, p)))

    def kopya(word, predecessor_attrs=None):
        return set(onb(word, predecessor_attrs))

    for m in (attributes, morphotactics, rulebasedanalyzer):
        m.calculate_phonetic_attributes = kopya

    def initial(cls, st, tail):
        return cls(tail, st.to_, [morphotactics.SurfaceTransition(st.surface, st)], set(st.attrs), st.to_.terminal)

    morphotactics.SearchPath.initial = classmethod(initial)
    attributes._yamali = True


class Cozumleyici:
    def __init__(self):
        logging.disable(logging.CRITICAL)  # zeyrek her sonucu log'a yazıyor
        import zeyrek
        zeyrek_yama()
        self.an = zeyrek.MorphAnalyzer().analyzer
        self.onbellek = {}

    def __call__(self, kelime):
        """Döndürür: (n_analiz, kok, tur, parcalar) ; parcalar = [(bas, son, ek_id)] orijinal kelime içinde, kök hariç."""
        if kelime in self.onbellek:
            return self.onbellek[kelime]
        harita = [i for i, c in enumerate(kelime) if c not in "'’"]  # normal kelimedeki harf -> orijinal konum
        norm = kucuk("".join(kelime[i] for i in harita))
        sonuc = (0, "", "", [])
        if len(norm) == len(harita):
            try:
                cozum = self.an.analyze(norm)
            except Exception:
                cozum = []
            if cozum:
                # en az ekli çözümleme (ör. Mardin: 'Mardin' > 'Mardi+n'). Eşitlikte olumsuzluksuz çözümleme, sonra
                # isim-fiil (-ma/-me, Inf2) tercih edilir, sonra zeyrek'in ilk önerisi (14 Aralık): -ma/-me hem isim-fiil
                # hem olumsuzluk olabiliyor ("ödeme", "açılma", "satmaya") ve zeyrek çoğu zaman önce Neg+Imp / Neg+Opt
                # öneriyor; TBMM metninde bu kelimelerin neredeyse hepsi isim-fiil (elle denetim: notlar/ana_altyapi.md §35).
                a = min(cozum, key=lambda x: (sum(1 for _, s in x.morphemes[1:] if s),
                                              any(m.id_ == "Neg" for m, _ in x.morphemes),
                                              not any(m.id_ == "Inf2" for m, _ in x.morphemes),
                                              str(x)))  # son anahtar: sıra süreçten sürece değişmesin
                yuzey = [(m.id_, s) for m, s in a.morphemes]
                parcalar, k = [], 0
                if "".join(s for _, s in yuzey) == norm:
                    for j, (mid, s) in enumerate(yuzey):
                        if s and j > 0:
                            parcalar.append((harita[k], harita[k + len(s) - 1] + 1, mid))
                        k += len(s)
                else:  # yüzeyler birleşince kelimeyi vermiyorsa yalnız kök/ek ayrımı
                    if a.ending and len(a.stem) < len(norm):
                        parcalar.append((harita[len(a.stem)], harita[-1] + 1, "?"))
                sonuc = (len(cozum), a.dict_item.lemma, a.pos.value, parcalar)
        self.onbellek[kelime] = sonuc
        return sonuc


def belge_ozellik(d, coz, siklik):
    metin = metni_kur(d)
    kelimeler = [(m.start(), m.end(), m.group()) for m in KELIME.finditer(metin)]
    # her karakterin hangi kelimeye ait olduğu
    kel_no = {}
    for no, (b, s, _) in enumerate(kelimeler):
        for i in range(b, s):
            kel_no[i] = no
    satirlar = []
    for kb, ks, m, tid in zip(d["kar_bas"], d["kar_son"], d["metin"], d["token_id"]):
        nolar = sorted({kel_no[i] for i in range(kb, ks) if i in kel_no})
        r = {"tur": "kelime" if nolar else ("bayt" if not m else "noktalama" if re.search(r"[^\w\s]", m) else
                                             "sayi" if re.search(r"\d", m) else "bosluk")}
        if nolar:
            no = nolar[0]
            b, s, kel = kelimeler[no]
            n_an, kok, pos, parcalar = coz(kel)
            ekler = [mid for (pb, ps, mid) in parcalar if b + pb < ks and b + ps > kb]
            ek_bas = parcalar[0][0] + b if parcalar else s
            kokte = sum(1 for i in range(max(kb, b), min(ks, s)) if i < ek_bas)
            harf = max(1, min(ks, s) - max(kb, b))
            r.update({
                "kelime_no": no, "kelime": kel, "kelime_uzunluk": len(kel), "kelime_sikligi": siklik[kucuk(kel)],
                "n_analiz": n_an, "kok": kok, "pos": pos, "kelime_ek_sayisi": len(parcalar),
                "kelime_hal": next((HAL[mid] for _, _, mid in parcalar if mid in HAL), ""),
                "kelime_olumsuz": int(any(mid == "Neg" for _, _, mid in parcalar)),
                "kok_payi": round(kokte / harf, 3), "ek_var": int(bool(ekler)), "kesme": int("'" in m or "’" in m),
                "ekler": "|".join(ekler), "hal_eki": int(any(e in HAL for e in ekler)), "olumsuzluk_eki": int("Neg" in ekler),
                "zaman_eki": int(any(e in ZAMAN for e in ekler)), "iyelik_eki": int(any(e in IYELIK for e in ekler)),
                "cogul_eki": int("A3pl" in ekler), "kelimeyi_bitiriyor": int(ks >= s), "birden_cok_kelime": int(len(nolar) > 1),
            })
        satirlar.append(r)
    o = pd.DataFrame(satirlar)
    o.insert(0, "belge_poz", d["belge_poz"].values)
    o.insert(0, "belge_id", d["belge_id"].values)
    # kelime içi sıra ve kelimenin token sayısı
    if "kelime_no" in o:
        g = o.groupby("kelime_no", dropna=True)
        o["kelime_tok_sayisi"] = g["belge_poz"].transform("count")
        o["kelime_ici_sira"] = g.cumcount().where(o["kelime_no"].notna())
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klasor", default="sonuclar/token_kayit")
    ap.add_argument("--cikti", default="sonuclar/token_ozellik.csv.gz")
    ap.add_argument("--siklik_klasor", default=None,
                    help="sıklıkların sayılacağı klasör (doğrulama için sonuclar/token_kayit: sayaç keşifte kurulur)")
    args = ap.parse_args()

    dosyalar = sorted(glob.glob(f"{args.klasor}/*.csv.gz"))
    belgeler = [pd.read_csv(f, usecols=["belge_id", "belge_poz", "token_id", "metin", "kar_bas", "kar_son"],
                            keep_default_na=False) for f in dosyalar]
    # derlem sıklıkları: varsayılan işlenen belgeler; doğrulamada --siklik_klasor sonuclar/token_kayit (keşif)
    kaynak = belgeler if not args.siklik_klasor else [
        pd.read_csv(f, usecols=["belge_id", "belge_poz", "token_id", "metin", "kar_bas", "kar_son"], keep_default_na=False)
        for f in sorted(glob.glob(f"{args.siklik_klasor}/*.csv.gz"))]
    siklik = Counter()
    for d in kaynak:
        siklik.update(kucuk(m.group()) for m in KELIME.finditer(metni_kur(d)))
    tok_siklik = Counter(t for d in kaynak for t in d["token_id"])

    coz = Cozumleyici()
    parcalar = []
    for j, d in enumerate(belgeler, 1):
        o = belge_ozellik(d, coz, siklik)
        o["token_sikligi"] = [tok_siklik[t] for t in d["token_id"]]
        parcalar.append(o)
        print(f"[{j}/{len(belgeler)}] {d['belge_id'].iloc[0]}: {len(o)} token, "
              f"çözümlenen kelime oranı {(o['n_analiz'] > 0).mean():.2f}")
    t = pd.concat(parcalar, ignore_index=True)
    t.to_csv(args.cikti, index=False, compression="gzip")
    k = t[t["tur"] == "kelime"]
    print(f"bitti: {len(t)} token; kelime token'ı {len(k)}; zeyrek çözümleyebildi %{100 * (k['n_analiz'] > 0).mean():.0f}; "
          f"ek içeren token %{100 * k['ek_var'].mean():.0f}")


if __name__ == "__main__":
    main()
