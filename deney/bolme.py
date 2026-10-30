"""Zorla morfem bölme: iğnedeki kritik kelimenin eki ayrı token olarak verilir.

Normal bölme:  " ödenmedi"  ->  Qwen'in kendi bölmesi (ör. ö|den|med|i)
Morfem bölme:  " öden" + "me" + "di"   (kök ve ekler ayrı ayrı token'lanıp birleştirilir)

Kök/ek ayrımı çiftin iki seçeneğinden çıkarılır:
    kesme işareti varsa:     Bursa'da   -> Bursa | ' | da
    yoksa ortak önek kök:    depoya / depodan -> depo | ya ; ödendi / ödenmedi -> öden | me | di

İki koşulda da iğnenin öncesi ve sonrası aynı şekilde token'lanır; fark yalnızca kelimenin içinde.
Üçüncü koşul "minimal": kökün Qwen bölmesine dokunulmaz, yalnız ek sınırını aşan token ayrılır.
Her bölme için iğnenin log olasılığı (log_p) kaydedilir: model bölmeyi ne kadar doğal buluyor.
Kapı testi: tam önbellekte morfem bölmenin doğruluğu %90 ve üstü, normalden en fazla 5 puan düşük olmalı.

Örnek:
    python deney/bolme.py --cikti sonuclar/bolme_kapi.csv
"""

import argparse
import csv
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dongu import igne_yerlestir, oran, press_kur, samanlik_oku, sohbet_parcalari
from uc_secenek import calistir, puanla, soru_metni

ALANLAR = [
    "cift_id", "sablon_id", "kategori", "surum", "belge_id", "bolme", "parcalar", "log_p", "yontem", "butce", "kalan_token",
    "igne_tok", "ek_tok", "igne_tutulan", "kelime_tutulan", "ek_tutulan", "p_dogru", "p_karsi", "p_yok", "kutle",
    "cevap", "sure_sn",
]


def bol(kelime, karsi, govde=None):
    """Kelimeyi kök ve ek parçalarına ayırır (karşı seçenekle ortak önek = kök).

    govde verilirse kök odur (ana set: gişede / gişeden ortak öneki "gişede" olurdu, gövde "gişe")."""
    if "'" in kelime:
        kok, ek = kelime.split("'", 1)
        return kok, ["'", ek]
    if govde and kelime.startswith(govde):
        i = len(govde)
    else:
        i = 0
        while i < min(len(kelime), len(karsi)) and kelime[i] == karsi[i]:
            i += 1
    kok, ek = kelime[:i], kelime[i:]
    if ek[:2] in ("ma", "me") and len(ek) > 2 and ek not in ("maz", "mez"):
        return kok, [ek[:2], ek[2:]]
    return kok, [ek]


def igne_tokenleri(tok, igne, kelime, karsi, bolme, govde=None):
    """İğneyi (başında boşlukla) token'lar. Döndürür: token listesi, kelime aralığı, ek aralığı, parça yazısı.

    normal:  Qwen'in kendi bölmesi.
    morfem:  kök ve her ek ayrı ayrı token'lanır (kök de baştan token'lanır: " kasa" -> k|asa).
    minimal: kökün Qwen bölmesine dokunulmaz; yalnız ek sınırını aşan token ikiye ayrılır ve ek(ler) ayrı
             token'lanır (kas|aya -> kas|a|ya). Normal bölmeye en yakın morfem bölmesi.
    """
    j = igne.index(kelime)
    kok, ekler = bol(kelime, karsi, govde)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    seg = " " + igne
    kb, eb, ks = 1 + j, 1 + j + len(kok), 1 + j + len(kelime)
    e = tok(seg, add_special_tokens=False, return_offsets_mapping=True)
    ids, ofs = e["input_ids"], e["offset_mapping"]
    if bolme == "normal":
        kelime_t = [i for i, (b, s) in enumerate(ofs) if s > kb and b < ks]
        ek_t = [i for i, (b, s) in enumerate(ofs) if s > eb and b < ks]
        parcalar = "|".join(tok.decode([ids[i]]) for i in kelime_t)
        return ids, (kelime_t[0], kelime_t[-1] + 1), (ek_t[0], ek_t[-1] + 1), parcalar
    if bolme == "morfem":
        once, sonra = igne[:j], igne[j + len(kelime):]
        yeni = enc(" " + once.rstrip(" ")) if once.strip() else []
        k0 = len(yeni)
        yeni += enc(" " + kok)
    elif bolme == "minimal":
        yeni, k0 = [], None
        for t, (b, s) in zip(ids, ofs):
            if s <= kb:              # kelimeden önce (kelimenin baştaki boşluğu dahil değil)
                yeni.append(t)
                continue
            if k0 is None:
                k0 = len(yeni)
            if s <= eb:              # tamamen kökte
                yeni.append(t)
            else:                    # ek sınırını aşan token: kök kısmı ayrı token'lanır
                if b < eb:
                    yeni += enc(seg[b:eb])
                break
    else:
        raise ValueError(bolme)
    e0 = len(yeni)
    for p in ekler:
        yeni += enc(p)
    k1 = len(yeni)
    yeni += [t for t, (b, s) in zip(ids, ofs) if b >= ks]
    parcalar = "|".join(tok.decode([t]) for t in yeni[k0:k1])
    return yeni, (k0, k1), (e0, k1), parcalar


@torch.no_grad()
def log_olasilik(model, once_ids, igne_ids):
    """Bağlam verildiğinde iğnenin bu bölmeyle toplam log olasılığı (modelin bu bölmeyi ne kadar doğal bulduğu)."""
    ids = torch.tensor([once_ids + igne_ids], device=model.device)
    lp = model(input_ids=ids, logits_to_keep=len(igne_ids) + 1).logits[0, :-1].float().log_softmax(-1)
    return lp.gather(1, torch.tensor(igne_ids, device=model.device)[:, None]).sum().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ciftler", default="veri/pilot_ciftler_tbmm.jsonl")
    ap.add_argument("--samanlik", default="veri/ham/{belge_id}.txt")
    ap.add_argument("--cikti", default="sonuclar/bolme_kapi.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--baglam", type=int, default=8000)
    ap.add_argument("--yontemler", default="snapkv")
    ap.add_argument("--butceler", default="6144,5120,4096")
    ap.add_argument("--bolmeler", default="normal,morfem,minimal")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map="auto").eval()
    harfler = [tok.encode(h, add_special_tokens=False)[0] for h in ("A", "B", "C")]
    satirlar = [json.loads(s) for s in open(args.ciftler, encoding="utf-8") if s.strip()]
    kosullar = [("tam", None)] + [(y, int(b)) for y in args.yontemler.split(",") if y for b in args.butceler.split(",") if b]

    os.makedirs(os.path.dirname(args.cikti) or ".", exist_ok=True)
    yapilan = set()
    if os.path.exists(args.cikti):
        for r in csv.DictReader(open(args.cikti, encoding="utf-8")):
            yapilan.add((r["cift_id"], r["surum"], r["bolme"], r["yontem"], r["butce"]))
    yeni = not os.path.exists(args.cikti) or os.path.getsize(args.cikti) == 0
    dosya = open(args.cikti, "a", encoding="utf-8", newline="")
    yazici = csv.DictWriter(dosya, fieldnames=ALANLAR)
    if yeni:
        yazici.writeheader()

    t0 = time.time()
    for satir in satirlar:
        samanlik = samanlik_oku(tok, args.samanlik.format(**satir), args.baglam)
        metin, kar_bas = igne_yerlestir(samanlik, satir["igne"], satir["konum"])
        baglam_str, soru_eki = sohbet_parcalari(tok, metin)
        on = len(baglam_str) - len(metin)
        assert baglam_str[on + kar_bas - 1] == " "
        once_ids = tok.encode(baglam_str[:on + kar_bas - 1], add_special_tokens=False)
        sonra_ids = tok.encode(baglam_str[on + kar_bas + len(satir["igne"]):], add_special_tokens=False)
        s0, s1 = satir["secenekler"]
        kelime = satir["dogru"]
        karsi = s1 if kelime == s0 else s0
        sorular = [
            torch.tensor([tok.encode(soru_metni(satir["soru"], a, b) + soru_eki, add_special_tokens=False)],
                         device=model.device)
            for a, b in ((s0, s1), (s1, s0))
        ]
        for bolme in args.bolmeler.split(","):
            igne_ids, kel, ek, parcalar = igne_tokenleri(tok, satir["igne"], kelime, karsi, bolme)
            lp = log_olasilik(model, once_ids, igne_ids)
            n0 = len(once_ids)
            ids = torch.tensor([once_ids + igne_ids + sonra_ids], device=model.device)
            k_len = ids.shape[1]
            araliklar = {"igne": (n0, n0 + len(igne_ids)), "kritik": (n0 + kel[0], n0 + kel[1]),
                         "fark": (n0 + ek[0], n0 + ek[1])}
            for yontem, butce in kosullar:
                anahtar = (satir["cift_id"], satir["surum"], bolme, yontem, str(butce or ""))
                if anahtar in yapilan:
                    continue
                kayit = {}
                press = press_kur(yontem, butce, k_len, araliklar, kayit, False) if butce else None
                t = time.time()
                sonuclar, kalan = calistir(model, ids, sorular, press, harfler)
                p_d, p_k, p_y, kutle, cevap = puanla(sonuclar, satir["secenekler"], satir["dogru"])
                yazici.writerow({
                    "cift_id": satir["cift_id"], "sablon_id": satir["sablon_id"], "kategori": satir["kategori"],
                    "surum": satir["surum"], "belge_id": satir["belge_id"], "bolme": bolme, "parcalar": parcalar, "log_p": round(lp, 3),
                    "yontem": yontem, "butce": butce or "", "kalan_token": kalan, "igne_tok": len(igne_ids),
                    "ek_tok": ek[1] - ek[0], "igne_tutulan": oran(kayit, "igne"), "kelime_tutulan": oran(kayit, "kritik"),
                    "ek_tutulan": oran(kayit, "fark"), "p_dogru": round(p_d, 4), "p_karsi": round(p_k, 4),
                    "p_yok": round(p_y, 4), "kutle": round(kutle, 4), "cevap": cevap, "sure_sn": round(time.time() - t, 2),
                })
                dosya.flush()
                print(f"{satir['cift_id']} {satir['surum']} {bolme:6} {parcalar:22} {yontem} {butce or ''}: "
                      f"cevap={cevap} doğru={p_d:.2f} karşı={p_k:.2f} yok={p_y:.2f} ek_tutulan={oran(kayit, 'fark'):.2f}")

    dosya.close()
    print(f"bitti: {time.time() - t0:.0f} sn, en yüksek GPU bellek {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
