"""Modelin kendi ayırması: iğnedeki kelimeyi modele kök ve eklerine ayırtır, bu cevabın sıkıştırmayla nasıl değiştiğine bakar.

Tokenizer'ın bölmesi sıkıştırmadan etkilenmez; burada ölçülen, modelin önbellekten okuyup ürettiği ayırmadır.
Kelime soruda geçmez: model cümleyi boşluklu görür, kelimeyi önbellekten bulmak zorundadır.

    Metinde şu cümle geçiyor: "Fatura mart ayında ___." Boşluktaki kelimeyi ... kök ve eklerine ayır.
    beklenen cevap: öd-en-me-di (v2)

Sütunlar:
    cevap         modelin ürettiği ilk satır
    secilen       dogru (bu sürümün kelimesi), karsi (çiftin öbür sürümünün kelimesi),
                  kismi (kelimenin baştan bir parçası, örn. Rize'de yerine Rize) ya da diger
    kritik_dogru  (yalnızca --gorev ayir; kelime yanlışsa 0)
                  olumsuzluk: "ma/me" ayrı bir parça olarak var mı, sürüme uygun mu
                  hal_eki:    son parça bu sürümün eki mi (depo-ya / depo-dan)
                  kok:        ilk parça bu sürümün kökü mü (Bursa / Bolu)

Örnek:
    python deney/model_ayir.py --ciftler veri/pilot_ciftler_taslak.jsonl --gorev bul --cikti sonuclar/bul_taslak.csv
    python deney/model_ayir.py --ciftler veri/pilot_ciftler_taslak.jsonl --gorev ayir --cikti sonuclar/ayir_taslak.csv
"""

import argparse
import csv
import json
import os
import re
import time
from contextlib import nullcontext

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from dongu import igne_yerlestir, oran, press_kur, samanlik_oku, sohbet_parcalari, token_araligi

ALANLAR = ["cift_id", "kategori", "surum", "etiket", "yontem", "butce", "kalan_token", "igne_tutulan",
           "kritik_tutulan", "cevap", "kelime", "secilen", "kritik_dogru", "sure_sn"]


def kucult(m):
    return m.replace("I", "ı").replace("İ", "i").lower()


def normal(m):
    return re.sub(r"[-–'’\".\s]", "", kucult(m))


def parcalar(cevap):
    cevap = cevap.strip().strip("\"'“”.").split()[0] if cevap.strip() else ""
    return [normal(p) for p in re.split(r"[-–+]", cevap) if normal(p)]


def soru_metni(bosluklu, gorev):
    giris = f"\n\nSoru: Metinde şu cümle geçiyor: \"{bosluklu}\" Boşluğa (___) gelen kelime metinde aynen yazıyor."
    if gorev == "bul":
        return giris + "\nBoşluğa gelen kelimeyi metindeki hâliyle yaz. Yalnızca o tek kelimeyi yaz."
    return (giris + " Cümlede görünen kelimeleri değil, boşluğa gelen kelimeyi kullan."
            "\nO kelimeyi metindeki hâliyle yaz ve kök ile eklerine tire koyarak ayır "
            "(örnek biçim: evlerimizden → ev-ler-imiz-den). Yalnızca ayrılmış kelimeyi yaz.")


def kritik_dogru(satir, parca, secilen):
    kat = satir["kategori"]
    if not parca or secilen == "diger":
        return 0  # yanlış kelimeyi doğru ayırmak sayılmaz
    if kat == "olumsuzluk":
        return int(any(p in ("ma", "me") for p in parca) == (satir["etiket"] == 0))
    k0, k1 = satir["kritik_aralik"]
    beklenen = normal(satir["igne"][k0:k1])
    if kat == "hal_eki":
        return int(parca[-1] in (beklenen, beklenen.lstrip("y")))
    return int(parca[0] == beklenen)


@torch.no_grad()
def uret(model, tok, cache, k_len, q, maks=24):
    """Açgözlü üretim; satır sonu ya da cümle sonu token'ında durur."""
    dur = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    pos = torch.arange(k_len, k_len + q.shape[1], device=model.device).unsqueeze(0)
    cikis = model(input_ids=q, past_key_values=cache, position_ids=pos, logits_to_keep=1)
    p, uretilen = k_len + q.shape[1], []
    for _ in range(maks):
        nxt = cikis.logits[0, -1].argmax().item()
        if nxt in dur or "\n" in tok.decode(uretilen + [nxt]):
            break
        uretilen.append(nxt)
        cikis = model(input_ids=torch.tensor([[nxt]], device=model.device), past_key_values=cache,
                      position_ids=torch.tensor([[p]], device=model.device), logits_to_keep=1)
        p += 1
    return tok.decode(uretilen).strip()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ciftler", default="veri/pilot_ciftler.jsonl")
    ap.add_argument("--samanlik", default="veri/ham/{belge_id}.txt")
    ap.add_argument("--cikti", default="sonuclar/ayir.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--baglam", type=int, default=8000)
    ap.add_argument("--yontemler", default="snapkv,streaming")
    ap.add_argument("--butceler", default="512")
    ap.add_argument("--gorev", choices=["bul", "ayir"], default="bul",
                    help="bul: yalnızca boşluktaki kelimeyi yazdırır; ayir: kelimeyi kök ve eklerine de ayırtır")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map="auto").eval()
    satirlar = [json.loads(s) for s in open(args.ciftler, encoding="utf-8") if s.strip()]
    v2ler = {r["cift_id"]: r for r in satirlar if r["surum"] == "v2"}
    kosullar = [("tam", None)] + [(y, int(b)) for y in args.yontemler.split(",") if y
                                  for b in args.butceler.split(",") if b]

    os.makedirs(os.path.dirname(args.cikti) or ".", exist_ok=True)
    dosya = open(args.cikti, "w", encoding="utf-8", newline="")
    yazici = csv.DictWriter(dosya, fieldnames=ALANLAR)
    yazici.writeheader()

    samanliklar = {}
    for satir in satirlar:
        # Kritik kelimenin sırası v2'den alınır (olumlu sürümde kritik aralık yok)
        v2 = v2ler[satir["cift_id"]]
        sira = v2["igne"][:v2["kritik_aralik"][0]].count(" ")
        kelimeler = {}
        for ad in ("v1", "v2"):
            r = v2 if ad == "v2" else next(x for x in satirlar if x["cift_id"] == satir["cift_id"] and x["surum"] == "v1")
            kelimeler[ad] = normal(r["igne"].split(" ")[sira])
        sozcuk = satir["igne"].split(" ")
        sozcuk[sira] = "___" + ("." if sozcuk[sira].endswith(".") else "")
        bosluklu = " ".join(sozcuk)
        karsi = "v1" if satir["surum"] == "v2" else "v2"

        yol = args.samanlik.format(**satir)
        if yol not in samanliklar:
            samanliklar[yol] = samanlik_oku(tok, yol, args.baglam)
        metin, kar_bas = igne_yerlestir(samanliklar[yol], satir["igne"], satir["konum"])
        baglam_str, soru_eki = sohbet_parcalari(tok, metin)
        on = len(baglam_str) - len(metin)
        enc = tok(baglam_str, add_special_tokens=False, return_offsets_mapping=True)
        igne = token_araligi(enc["offset_mapping"], on, kar_bas, kar_bas + len(satir["igne"]))
        kritik = None
        if satir.get("kritik_aralik"):
            k0, k1 = satir["kritik_aralik"]
            kritik = token_araligi(enc["offset_mapping"], on, kar_bas + k0, kar_bas + k1)
        ids = torch.tensor([enc["input_ids"]], device=model.device)
        k_len = ids.shape[1]
        q = torch.tensor([tok.encode(soru_metni(bosluklu, args.gorev) + soru_eki, add_special_tokens=False)], device=model.device)

        for yontem, butce in kosullar:
            kayit = {}
            press = press_kur(yontem, butce, k_len, {"igne": igne, "kritik": kritik}, kayit, False) if butce else None
            t = time.time()
            cache = DynamicCache()
            with press(model) if press is not None else nullcontext():
                model.model(input_ids=ids, past_key_values=cache)
            kalan = cache.get_seq_length()
            cevap = uret(model, tok, cache, k_len, q)
            parca = parcalar(cevap)
            if args.gorev == "bul":
                parca = [normal(cevap.split()[0])] if cevap.split() else []
            kelime = "".join(parca)
            hedef = kelimeler[satir["surum"]]
            secilen = ("dogru" if kelime == hedef else "karsi" if kelime == kelimeler[karsi]
                       else "kismi" if len(kelime) >= 3 and hedef.startswith(kelime) else "diger")
            yazici.writerow({
                "cift_id": satir["cift_id"], "kategori": satir["kategori"], "surum": satir["surum"],
                "etiket": satir["etiket"], "yontem": yontem, "butce": butce or "", "kalan_token": kalan,
                "igne_tutulan": oran(kayit, "igne"), "kritik_tutulan": oran(kayit, "kritik") if kritik else "",
                "cevap": cevap, "kelime": kelime, "secilen": secilen,
                "kritik_dogru": kritik_dogru(satir, parca, secilen) if args.gorev == "ayir" else "", "sure_sn": round(time.time() - t, 2),
            })
            dosya.flush()
            print(f"{satir['cift_id']} {satir['surum']} {yontem:<9} {butce or '':<4} {secilen:<5} "
                  f"cevap={cevap}")
            del cache
    dosya.close()

    # Özet: koşul başına doğru kelime ve doğru ayırma oranı
    with open(args.cikti, encoding="utf-8") as fh:
        r = list(csv.DictReader(fh))
    for yontem, butce in kosullar:
        alt = [x for x in r if x["yontem"] == yontem and x["butce"] == str(butce or "")]
        print(f"{yontem} {butce or ''}: doğru kelime {sum(x['secilen'] == 'dogru' for x in alt)}/{len(alt)}, "
              f"eki eksik {sum(x['secilen'] == 'kismi' for x in alt)}, karşı sürüm {sum(x['secilen'] == 'karsi' for x in alt)}"
              + (f", doğru ayırma {sum(x['kritik_dogru'] == '1' for x in alt)}/{len(alt)}" if args.gorev == "ayir" else ""))


if __name__ == "__main__":
    main()
