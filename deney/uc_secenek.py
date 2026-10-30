"""Üç seçenekli soru: A/B'ye ek olarak "C) Metinde bu bilgi yok".

Amaç: olumsuzlukta "iğne tamamen kayboldu" ile "iğne var, ek kayboldu" hatalarını ayırmak.
    iğne duruyor        -> doğru seçenek
    iğne kayboldu       -> C (yok)
    iğne var, ek gitti  -> karşı seçenek (ödenmedi yerine ödendi)
A ile B iki sırayla sorulur, C hep üçüncü. Olasılıklar A+B+C'ye bölünüp iki sıranın ortalaması alınır.

Örnek:
    python deney/uc_secenek.py --cikti sonuclar/uc_secenek.csv
    python deney/uc_secenek.py --kategoriler olumsuzluk,hal_eki --yontemler snapkv --butceler 512
    python deney/uc_secenek.py --soru-once --cikti sonuclar/uc_secenek_once.csv

--soru-once: soru bağlamla birlikte sıkıştırılır (soruyu bilen sıkıştırma; SnapKV makalesindeki kurulum).
Varsayılan: soru sıkıştırmadan sonra eklenir (soruyu bilmeyen sıkıştırma).
"""

import argparse
import csv
import json
import os
import time
from contextlib import nullcontext

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from dongu import fark_araligi, igne_yerlestir, oran, press_kur, samanlik_oku, sohbet_parcalari, token_araligi

YOK = "Metinde bu bilgi yok"
ALANLAR = [
    "cift_id", "sablon_id", "kategori", "surum", "etiket", "konum", "yontem", "butce", "kalan_token",
    "igne_tutulan", "fark_tutulan", "igne_pencerede", "p_dogru", "p_karsi", "p_yok", "kutle", "cevap", "sure_sn",
]


def soru_metni(soru, a, b):
    return f"\n\nSoru: {soru}\nA) {a}\nB) {b}\nC) {YOK}\nYalnızca A, B ya da C harfiyle cevap ver."


@torch.no_grad()
def calistir(model, ids, sorular, press, harfler):
    """dongu.calistir ile aynı, ama A, B ve C olasılıklarını döndürür."""
    cache = DynamicCache()
    with press(model) if press is not None else nullcontext():
        model.model(input_ids=ids, past_key_values=cache)
    k_len = ids.shape[1]
    kalan = cache.get_seq_length()
    sonuclar = []
    for q in sorular:
        uzunluklar = [cache.get_seq_length(i) for i in range(len(cache))]
        pos = torch.arange(k_len, k_len + q.shape[1], device=model.device).unsqueeze(0)
        cikis = model(input_ids=q, past_key_values=cache, position_ids=pos, logits_to_keep=1)
        lp = cikis.logits[0, -1].float().log_softmax(-1)
        sonuclar.append([lp[h].exp().item() for h in harfler])
        for i, n in enumerate(uzunluklar):
            cache.layers[i].keys = cache.layers[i].keys[:, :, :n]
            cache.layers[i].values = cache.layers[i].values[:, :, :n]
    return sonuclar, kalan


@torch.no_grad()
def calistir_once(model, ids_listesi, eki, presler, harfler):
    """Soru bağlamla birlikte sıkıştırılır; her soru sırası için ayrı ön doldurma, sonra asistan başlangıcı."""
    sonuclar = []
    for ids, press in zip(ids_listesi, presler):
        cache = DynamicCache()
        with press(model) if press is not None else nullcontext():
            model.model(input_ids=ids, past_key_values=cache)
        k_len = ids.shape[1]
        pos = torch.arange(k_len, k_len + eki.shape[1], device=model.device).unsqueeze(0)
        cikis = model(input_ids=eki, past_key_values=cache, position_ids=pos, logits_to_keep=1)
        lp = cikis.logits[0, -1].float().log_softmax(-1)
        sonuclar.append([lp[h].exp().item() for h in harfler])
    return sonuclar, cache.get_seq_length()


def puanla(sonuclar, secenekler, dogru):
    """Sıra 1'de A = secenekler[0], sıra 2'de A = secenekler[1]; C her iki sırada da 'yok'."""
    (a1, b1, c1), (a2, b2, c2) = sonuclar
    t1, t2 = a1 + b1 + c1, a2 + b2 + c2
    p0 = (a1 / t1 + b2 / t2) / 2
    p1 = (b1 / t1 + a2 / t2) / 2
    p_yok = (c1 / t1 + c2 / t2) / 2
    p_dogru, p_karsi = (p0, p1) if dogru == secenekler[0] else (p1, p0)
    cevap = max([("dogru", p_dogru), ("karsi", p_karsi), ("yok", p_yok)], key=lambda x: x[1])[0]
    return p_dogru, p_karsi, p_yok, (t1 + t2) / 2, cevap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ciftler", default="veri/pilot_ciftler.jsonl")
    ap.add_argument("--samanlik", default="veri/ham/{belge_id}.txt")
    ap.add_argument("--cikti", default="sonuclar/uc_secenek.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--baglam", type=int, default=8000)
    ap.add_argument("--kategoriler", default="olumsuzluk")
    ap.add_argument("--yontemler", default="snapkv,streaming")
    ap.add_argument("--butceler", default="4096,2048,1024,512,256")
    ap.add_argument("--soru-once", action="store_true", help="soruyu bağlamla birlikte sıkıştır")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map="auto").eval()
    harfler = []
    for h in ("A", "B", "C"):
        i = tok.encode(h, add_special_tokens=False)
        assert len(i) == 1, f"{h} tek token olmalı"
        harfler.append(i[0])

    kategoriler = set(args.kategoriler.split(","))
    tum = [json.loads(s) for s in open(args.ciftler, encoding="utf-8") if s.strip()]
    surumler = {(r["cift_id"], r["surum"]): r["igne"] for r in tum}
    satirlar = [r for r in tum if r["kategori"] in kategoriler]
    yontemler = [y for y in args.yontemler.split(",") if y]
    butceler = [int(b) for b in args.butceler.split(",") if b]

    os.makedirs(os.path.dirname(args.cikti) or ".", exist_ok=True)
    yapilan = set()
    if os.path.exists(args.cikti):
        for r in csv.DictReader(open(args.cikti, encoding="utf-8")):
            yapilan.add((r["cift_id"], r["surum"], r["yontem"], r["butce"]))
    yeni = not os.path.exists(args.cikti) or os.path.getsize(args.cikti) == 0
    dosya = open(args.cikti, "a", encoding="utf-8", newline="")
    yazici = csv.DictWriter(dosya, fieldnames=ALANLAR)
    if yeni:
        yazici.writeheader()

    samanliklar = {}
    t0 = time.time()
    for satir in satirlar:
        yol = args.samanlik.format(**satir)
        if yol not in samanliklar:
            samanliklar[yol] = samanlik_oku(tok, yol, args.baglam)
        samanlik = samanliklar[yol]
        s0, s1 = satir["secenekler"]
        ortak = {k: satir.get(k) for k in ("cift_id", "sablon_id", "kategori", "surum", "etiket", "konum")}
        soru_eki = sohbet_parcalari(tok, samanlik)[1]
        sorular = [
            torch.tensor([tok.encode(soru_metni(satir["soru"], a, b) + soru_eki, add_special_tokens=False)],
                         device=model.device)
            for a, b in ((s0, s1), (s1, s0))
        ]

        # İğnesiz kontrol: çift başına bir kez (v1 satırında). Beklenen cevap: yok.
        if satir["surum"] == "v1" and (satir["cift_id"], "", "ignesiz", "") not in yapilan:
            baglam_str, _ = sohbet_parcalari(tok, samanlik)
            ids0 = torch.tensor([tok(baglam_str, add_special_tokens=False)["input_ids"]], device=model.device)
            t = time.time()
            sonuclar, kalan = calistir(model, ids0, sorular, None, harfler)
            p_d, p_k, p_y, kutle, cevap = puanla(sonuclar, satir["secenekler"], satir["dogru"])
            yazici.writerow({**ortak, "surum": "", "etiket": "", "yontem": "ignesiz", "butce": "", "kalan_token": kalan,
                             "igne_tutulan": "", "fark_tutulan": "", "igne_pencerede": "",
                             "p_dogru": round(p_d, 4), "p_karsi": round(p_k, 4), "p_yok": round(p_y, 4),
                             "kutle": round(kutle, 4), "cevap": cevap, "sure_sn": round(time.time() - t, 2)})
            dosya.flush()
            print(f"{ortak['cift_id']} iğnesiz: cevap={cevap} p_yok={p_y:.3f} kütle={kutle:.2f}")

        metin, kar_bas = igne_yerlestir(samanlik, satir["igne"], ortak["konum"])
        baglam_str, _ = sohbet_parcalari(tok, metin)
        on = len(baglam_str) - len(metin)
        enc = tok(baglam_str, add_special_tokens=False, return_offsets_mapping=True)
        igne_bas, igne_son = token_araligi(enc["offset_mapping"], on, kar_bas, kar_bas + len(satir["igne"]))
        fark = None
        karsi = surumler.get((satir["cift_id"], "v2" if satir["surum"] == "v1" else "v1"))
        fa = fark_araligi(tok, satir["igne"], karsi) if karsi else None
        if fa:
            fark = token_araligi(enc["offset_mapping"], on, kar_bas + fa[0], kar_bas + fa[1])
        araliklar = {"igne": (igne_bas, igne_son), "kritik": None, "fark": fark}
        ids = torch.tensor([enc["input_ids"]], device=model.device)
        k_len = ids.shape[1]
        if args.soru_once:
            ids_listesi = []
            for a, b in ((s0, s1), (s1, s0)):
                # Soru ayrı token'lanıp eklenir: metin sonu ile soru başı birleşip iğne aralığını kaydırmasın
                tam_ids = enc["input_ids"] + tok.encode(soru_metni(satir["soru"], a, b), add_special_tokens=False)
                ids_listesi.append(torch.tensor([tam_ids], device=model.device))
            eki = torch.tensor([tok.encode(soru_eki, add_special_tokens=False)], device=model.device)

        for yontem, butce in [("tam", None)] + [(y, b) for y in yontemler for b in butceler]:
            if (str(ortak["cift_id"]), str(ortak["surum"]), yontem, str(butce or "")) in yapilan:
                continue
            kayit = {}
            t = time.time()
            if args.soru_once:
                presler = [press_kur(yontem, butce, i.shape[1], araliklar, kayit, False) if butce is not None else None
                           for i in ids_listesi]
                sonuclar, kalan = calistir_once(model, ids_listesi, eki, presler, harfler)
            else:
                press = press_kur(yontem, butce, k_len, araliklar, kayit, False) if butce is not None else None
                sonuclar, kalan = calistir(model, ids, sorular, press, harfler)
            p_d, p_k, p_y, kutle, cevap = puanla(sonuclar, satir["secenekler"], satir["dogru"])
            son_len = ids_listesi[-1].shape[1] if args.soru_once else k_len
            pencerede = int(igne_bas >= son_len - (kalan - 4)) if yontem == "streaming" else ""
            yazici.writerow({**ortak, "yontem": yontem, "butce": butce or "", "kalan_token": kalan,
                             "igne_tutulan": oran(kayit, "igne"), "fark_tutulan": oran(kayit, "fark") if fark else "",
                             "igne_pencerede": pencerede, "p_dogru": round(p_d, 4), "p_karsi": round(p_k, 4),
                             "p_yok": round(p_y, 4), "kutle": round(kutle, 4), "cevap": cevap,
                             "sure_sn": round(time.time() - t, 2)})
            dosya.flush()
            print(f"{ortak['cift_id']} {ortak['surum']} {yontem} {butce or ''}: cevap={cevap} "
                  f"doğru={p_d:.2f} karşı={p_k:.2f} yok={p_y:.2f} kütle={kutle:.2f} iğne_tutulan={oran(kayit, 'igne'):.2f}")

    dosya.close()
    print(f"bitti: {time.time() - t0:.0f} sn, en yüksek GPU bellek {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    # Notebook'ta %run ile art arda çalıştırınca GPU belleği bir sonrakine kalsın
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
