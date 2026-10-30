"""Deney döngüsü: iğneyi samanlığa yerleştirir, önbelleği sıkıştırır, cevabı A/B harfiyle puanlar.

Örnek:
    python deney/dongu.py --ciftler veri/pilot_ciftler.jsonl --cikti sonuclar/deneme.csv
    python deney/dongu.py --yontemler streaming --konum son --cikti sonuclar/pozitif_kontrol.csv
    python deney/dongu.py --yontemler streaming --butceler 512 --elle 3
"""

import argparse
import csv
import json
import os
import time
from contextlib import nullcontext

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from kvpress import RandomPress, SnapKVPress, StreamingLLMPress
from kvpress.utils import compute_n_kept

YONTEMLER = {"random": RandomPress, "snapkv": SnapKVPress, "streaming": StreamingLLMPress}
KONUM_ARALIGI = {"bas": (0.10, 0.20), "orta": (0.45, 0.55), "son": (0.80, 0.90)}
ALANLAR = [
    "cift_id", "sablon_id", "kategori", "surum", "etiket", "dil", "konum", "yontem", "butce",
    "baglam_token", "kalan_token", "igne_tok_bas", "igne_tok_son", "igne_tutulan", "kritik_tutulan", "fark_tutulan",
    "igne_pencerede",
    "p_dogru", "p_secenek0", "kutle", "dogru_mu", "sure_sn",
]


def samanlik_oku(tok, yol, baglam):
    metin = open(yol, encoding="utf-8").read()
    return tok.decode(tok(metin, add_special_tokens=False)["input_ids"][:baglam])


def igne_yerlestir(samanlik, igne, konum):
    """İğneyi konum aralığının ortasından sonraki ilk cümle sınırına koyar."""
    alt, ust = KONUM_ARALIGI[konum]
    hedef = int(len(samanlik) * (alt + ust) / 2)
    yer = samanlik.find(". ", hedef)
    if yer == -1 or yer > len(samanlik) * ust:
        yer = samanlik.rfind(". ", 0, hedef)
    yer += 2
    return samanlik[:yer] + igne + " " + samanlik[yer:], yer


def sohbet_parcalari(tok, metin):
    """kvpress'in yaptığı gibi: bağlam kullanıcı mesajı, soru ve asistan başlangıcı ayrı parça."""
    ayirici = "#" * (len(metin) + 10)
    sablon = tok.apply_chat_template(
        [{"role": "user", "content": metin + ayirici}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False,
    )
    baglam_str, soru_eki = sablon.split(ayirici)
    assert baglam_str.endswith(metin)
    return baglam_str, soru_eki


def token_araligi(ofsetler, on, kar_bas, kar_son):
    tokenler = [i for i, (b, s) in enumerate(ofsetler) if s > on + kar_bas and b < on + kar_son]
    return tokenler[0], tokenler[-1] + 1


def fark_araligi(tok, igne, karsi):
    """İki sürümün token dizileri arasında farklı olan kısım, bu sürümün iğne cümlesindeki karakter aralığı olarak.

    Samanlıkta iğneden önce boşluk olduğu için cümle başına boşluk eklenip öyle bölünür (token_ek.py ile aynı)."""
    def bol(m):
        enc = tok(" " + m, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], [(b - 1, e - 1) for b, e in enc["offset_mapping"]]
    i1, o1 = bol(igne)
    i2, _ = bol(karsi)
    n = min(len(i1), len(i2))
    bas = 0
    while bas < n and i1[bas] == i2[bas]:
        bas += 1
    son = 0
    while son < n - bas and i1[-1 - son] == i2[-1 - son]:
        son += 1
    if bas >= len(i1) - son:
        return None
    return max(0, o1[bas][0]), o1[len(i1) - 1 - son][1]


def press_kur(yontem, butce, k_len, araliklar, kayit, elle):
    """araliklar: {"igne": (bas, son), "kritik": ..., "fark": ...} token aralıkları (yoksa None); kayit her katman için tutulan oranı toplar."""
    igne_bas, igne_son = araliklar["igne"]
    oran = 1 - (butce + 0.5) / k_len
    press = YONTEMLER[yontem](compression_ratio=oran, **({"seed": butce} if yontem == "random" else {}))
    asil = press.score

    def score(module, hidden_states, keys, values, attentions, kwargs):
        s = asil(module, hidden_states, keys, values, attentions, kwargs)
        idx = s.topk(compute_n_kept(keys.shape[2], press.compression_ratio), dim=-1).indices
        for ad, aralik in araliklar.items():
            if aralik is not None:
                tutulan = ((idx >= aralik[0]) & (idx < aralik[1])).sum(-1).float()
                kayit.setdefault(ad, []).append((tutulan / (aralik[1] - aralik[0])).mean().item())
        if elle and module.layer_idx == 0:
            secilen = idx[0, 0].sort().values.tolist()
            yakin = [i for i in secilen if igne_bas is not None and igne_bas - 3 <= i < igne_son + 3]
            print(f"    [elle] katman 0, kafa 0: {len(secilen)} kayıt, ilk 6 {secilen[:6]}, son 3 {secilen[-3:]}, "
                  f"iğne {igne_bas}-{igne_son} civarında tutulan {yakin}")
        return s

    press.score = score
    return press


def oran(kayit, ad):
    """Katmanlar üzerinden ortalama tutulma oranı; sıkıştırma yoksa 1."""
    return round(sum(kayit[ad]) / len(kayit[ad]), 4) if kayit.get(ad) else 1.0


def soru_metni(soru, a, b):
    return f"\n\nSoru: {soru}\nA) {a}\nB) {b}\nYalnızca A ya da B harfiyle cevap ver."


@torch.no_grad()
def calistir(model, tok, ids, sorular, press, id_a, id_b):
    """Bağlamı bir kez sıkıştırır, her soru sırası için A ve B olasılığını döndürür."""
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
        sonuclar.append((lp[id_a].exp().item(), lp[id_b].exp().item()))
        for i, n in enumerate(uzunluklar):
            cache.layers[i].keys = cache.layers[i].keys[:, :, :n]
            cache.layers[i].values = cache.layers[i].values[:, :, :n]
    return sonuclar, kalan


def puanla(sonuclar, secenekler, dogru):
    """Sıra 1'de A = secenekler[0], sıra 2'de A = secenekler[1]. İki sıranın ortalaması alınır."""
    (a1, b1), (a2, b2) = sonuclar
    p0 = (a1 / (a1 + b1) + b2 / (a2 + b2)) / 2
    p_dogru = p0 if dogru == secenekler[0] else 1 - p0
    kutle = (a1 + b1 + a2 + b2) / 2
    return p_dogru, p0, kutle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ciftler", default="veri/pilot_ciftler.jsonl")
    ap.add_argument("--samanlik", default="veri/ham/{belge_id}.txt")
    ap.add_argument("--cikti", default="sonuclar/deneme.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--baglam", type=int, default=8000)
    ap.add_argument("--yontemler", default="random,snapkv,streaming")
    ap.add_argument("--butceler", default="4096,2048,1024,512,256")
    ap.add_argument("--konum", default=None, help="Dosyadaki konumu ezer (örn. pozitif kontrol için son)")
    ap.add_argument("--ignesiz", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--elle", type=int, default=0, help="İlk N sıkıştırmalı çalıştırmada tutulan kayıtları yazdır")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map="auto").eval()
    id_a, id_b = (tok.encode(h, add_special_tokens=False) for h in ("A", "B"))
    assert len(id_a) == 1 and len(id_b) == 1, "A ve B tek token olmalı"
    id_a, id_b = id_a[0], id_b[0]

    satirlar = [json.loads(s) for s in open(args.ciftler, encoding="utf-8") if s.strip()]
    surumler = {(r["cift_id"], r["surum"]): r["igne"] for r in satirlar}
    yontemler = [y for y in args.yontemler.split(",") if y]
    butceler = [int(b) for b in args.butceler.split(",") if b]

    os.makedirs(os.path.dirname(args.cikti) or ".", exist_ok=True)
    yapilan = set()
    if os.path.exists(args.cikti):
        for r in csv.DictReader(open(args.cikti, encoding="utf-8")):
            yapilan.add((r["cift_id"], r["surum"], r["konum"], r["yontem"], r["butce"]))
    yeni = not os.path.exists(args.cikti) or os.path.getsize(args.cikti) == 0
    dosya = open(args.cikti, "a", encoding="utf-8", newline="")
    yazici = csv.DictWriter(dosya, fieldnames=ALANLAR)
    if yeni:
        yazici.writeheader()

    samanliklar = {}
    elle_kalan = args.elle
    ignesiz_yapilan = set()
    for satir in satirlar:
        konum = args.konum or satir["konum"]
        yol = args.samanlik.format(**satir)
        if yol not in samanliklar:
            samanliklar[yol] = samanlik_oku(tok, yol, args.baglam)
        samanlik = samanliklar[yol]
        s0, s1 = satir["secenekler"]
        ortak = {k: satir.get(k) for k in ("cift_id", "sablon_id", "kategori", "surum", "etiket", "dil")}
        ortak["konum"] = konum

        metin, kar_bas = igne_yerlestir(samanlik, satir["igne"], konum)
        baglam_str, soru_eki = sohbet_parcalari(tok, metin)
        on = len(baglam_str) - len(metin)
        enc = tok(baglam_str, add_special_tokens=False, return_offsets_mapping=True)
        igne_bas, igne_son = token_araligi(enc["offset_mapping"], on, kar_bas, kar_bas + len(satir["igne"]))
        kritik = None
        if satir.get("kritik_aralik"):
            k0, k1 = satir["kritik_aralik"]
            kritik = token_araligi(enc["offset_mapping"], on, kar_bas + k0, kar_bas + k1)
        # Ayırt edici token'lar: bu sürümde, çiftin öbür sürümünden farklı bölünen token'lar
        fark = None
        karsi = surumler.get((satir["cift_id"], "v2" if satir["surum"] == "v1" else "v1"))
        fa = fark_araligi(tok, satir["igne"], karsi) if karsi else None
        if fa:
            fark = token_araligi(enc["offset_mapping"], on, kar_bas + fa[0], kar_bas + fa[1])
        araliklar = {"igne": (igne_bas, igne_son), "kritik": kritik, "fark": fark}
        ids = torch.tensor([enc["input_ids"]], device=model.device)
        k_len = ids.shape[1]
        sorular = [
            torch.tensor([tok.encode(soru_metni(satir["soru"], a, b) + soru_eki, add_special_tokens=False)],
                         device=model.device)
            for a, b in ((s0, s1), (s1, s0))
        ]

        kosullar = [("tam", None)] + [(y, b) for y in yontemler for b in butceler]
        for yontem, butce in kosullar:
            anahtar = (str(ortak["cift_id"]), str(ortak["surum"]), konum, yontem, str(butce or ""))
            if anahtar in yapilan:
                continue
            kayit = {}
            press = None
            if butce is not None:
                press = press_kur(yontem, butce, k_len, araliklar, kayit, elle_kalan > 0)
                elle_kalan -= 1
            t = time.time()
            sonuclar, kalan = calistir(model, tok, ids, sorular, press, id_a, id_b)
            p_dogru, p0, kutle = puanla(sonuclar, satir["secenekler"], satir["dogru"])
            pencerede = ""
            if yontem == "streaming":
                pencerede = int(igne_bas >= k_len - (kalan - 4))
            yazici.writerow({
                **ortak, "yontem": yontem, "butce": butce or "", "baglam_token": k_len, "kalan_token": kalan,
                "igne_tok_bas": igne_bas, "igne_tok_son": igne_son,
                "igne_tutulan": oran(kayit, "igne"), "kritik_tutulan": oran(kayit, "kritik") if kritik else "",
                "fark_tutulan": oran(kayit, "fark") if fark else "",
                "igne_pencerede": pencerede, "p_dogru": round(p_dogru, 4), "p_secenek0": round(p0, 4),
                "kutle": round(kutle, 4), "dogru_mu": int(p_dogru > 0.5), "sure_sn": round(time.time() - t, 2),
            })
            dosya.flush()
            print(f"{ortak['cift_id']} {ortak['surum']} {konum} {yontem} {butce or ''}: "
                  f"p_dogru={p_dogru:.3f} kütle={kutle:.2f} iğne_tutulan={oran(kayit, 'igne'):.2f}"
                  + (f" kritik_tutulan={oran(kayit, 'kritik'):.2f}" if kritik else "")
                  + (f" fark_tutulan={oran(kayit, 'fark'):.2f}" if fark else ""))

        # İğnesiz kontrol: çift başına bir kez, tam önbellek, aynı soru
        anahtar = (str(ortak["cift_id"]), "", konum, "ignesiz", "")
        if args.ignesiz and ortak["cift_id"] not in ignesiz_yapilan and anahtar not in yapilan:
            ignesiz_yapilan.add(ortak["cift_id"])
            baglam_str, _ = sohbet_parcalari(tok, samanlik)
            ids0 = torch.tensor([tok(baglam_str, add_special_tokens=False)["input_ids"]], device=model.device)
            t = time.time()
            sonuclar, kalan = calistir(model, tok, ids0, sorular, None, id_a, id_b)
            p_dogru, p0, kutle = puanla(sonuclar, satir["secenekler"], satir["dogru"])
            yazici.writerow({
                **ortak, "surum": "", "etiket": "", "yontem": "ignesiz", "butce": "", "baglam_token": ids0.shape[1],
                "kalan_token": kalan, "igne_tok_bas": "", "igne_tok_son": "", "igne_tutulan": "", "kritik_tutulan": "",
                "fark_tutulan": "", "igne_pencerede": "", "p_dogru": "", "p_secenek0": round(p0, 4), "kutle": round(kutle, 4),
                "dogru_mu": "", "sure_sn": round(time.time() - t, 2),
            })
            dosya.flush()
            print(f"{ortak['cift_id']} iğnesiz: P(secenek0)={p0:.3f} kütle={kutle:.2f}")

    dosya.close()
    print("en yüksek GPU bellek (GB):", round(torch.cuda.max_memory_allocated() / 1e9, 1))


if __name__ == "__main__":
    main()
