"""Token düzeyi tutulma kaydı: gerçek TBMM metninde (iğne yok) sıkıştırma hangi token'ları tutuyor?

Her belge için ilk 8000 token bir kez işlenir. Yöntemin her katmanda verdiği puanlardan, her bütçe için
token başına tutulma oranı hesaplanır (katman × kafa içinde kaç kez seçildi / katman × kafa sayısı).

Neden tek geçiş yetiyor: kvpress önbelleği her katmanın dikkati hesaplandıktan sonra budar; sonraki katmanların
girdisi tam dikkatle hesaplanır. Yani puanlar bütçeden bağımsız, bütçeler aynı puanların farklı top-k'leri.

Çıktı: sonuclar/token_kayit/{belge_id}.csv.gz, satır = belgedeki bir token.
    belge_poz, token_id, metin (belgedeki karşılığı), kar_bas, kar_son, kelime_basi, pencere, {yontem}_{butce}

Örnek:
    python deney/token_kayit.py
    python deney/token_kayit.py --yontemler snapkv --butceler 4096 --belgeler tbmm-28-2-003
"""

import argparse
import os
import time

import pandas as pd
import torch
import kvpress
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from dongu import samanlik_oku, sohbet_parcalari

YONTEMLER = {"snapkv": "SnapKVPress", "knorm": "KnormPress", "expected": "ExpectedAttentionPress"}
PENCERE = 64  # SnapKV gözlem penceresi (kvpress varsayılanı); bu token'lar analizde ayrı tutulur


def kaydedici(press, butceler, sayac):
    """press.score'u sarar: her katmanda her bütçe için seçilen token'ları sayar."""
    asil = press.score

    def score(module, hidden_states, keys, values, attentions, kwargs):
        s = asil(module, hidden_states, keys, values, attentions, kwargs)
        n = s.shape[-1]
        for b in butceler:
            idx = s.topk(min(b, n), dim=-1).indices.flatten()
            sayac[b] += torch.bincount(idx, minlength=n).float().cpu()
        sayac["birim"] += s.shape[0] * s.shape[1]
        return s

    press.score = score


@torch.no_grad()
def belge_isle(model, tok, metin, yontemler, butceler):
    baglam_str, _ = sohbet_parcalari(tok, metin)
    on = len(baglam_str) - len(metin)
    enc = tok(baglam_str, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([enc["input_ids"]], device=model.device)
    n = ids.shape[1]
    sutunlar = {}
    for ad in yontemler:
        sayac = {b: torch.zeros(n) for b in butceler}
        sayac["birim"] = 0
        press = getattr(kvpress, YONTEMLER[ad])(compression_ratio=0.5)
        kaydedici(press, butceler, sayac)
        with press(model):
            model.model(input_ids=ids, past_key_values=DynamicCache())
        for b in butceler:
            sutunlar[f"{ad}_{b}"] = (sayac[b] / sayac["birim"]).numpy()

    satirlar = []
    for i, (b, s) in enumerate(enc["offset_mapping"]):
        if b < on:
            continue
        kb, ks = b - on, s - on
        parca = metin[kb:ks]
        satirlar.append({
            "poz": i, "token_id": enc["input_ids"][i], "metin": parca, "kar_bas": kb, "kar_son": ks,
            "kelime_basi": int(kb == 0 or parca[:1].isspace() or metin[kb - 1].isspace()),
            "pencere": int(i >= n - PENCERE),
            **{k: round(float(v[i]), 4) for k, v in sutunlar.items()},
        })
    d = pd.DataFrame(satirlar)
    d.insert(1, "belge_poz", range(len(d)))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kunye", default="veri/tbmm_kunye.csv")
    ap.add_argument("--belgeler", default="", help="virgülle; boşsa künyedeki dahil=True belgelerin hepsi")
    ap.add_argument("--samanlik", default="veri/ham/{belge_id}.txt")
    ap.add_argument("--klasor", default="sonuclar/token_kayit")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--baglam", type=int, default=8000)
    ap.add_argument("--yontemler", default="snapkv,knorm,expected")
    ap.add_argument("--butceler", default="6144,5120,4096,3072,2048")
    args = ap.parse_args()

    yontemler = [y for y in args.yontemler.split(",") if y]
    eksik = [y for y in yontemler if not hasattr(kvpress, YONTEMLER[y])]
    if eksik:
        print(f"kvpress'te yok, atlanıyor: {eksik}")
        yontemler = [y for y in yontemler if y not in eksik]
    butceler = [int(b) for b in args.butceler.split(",") if b]
    if args.belgeler:
        belgeler = args.belgeler.split(",")
    else:
        k = pd.read_csv(args.kunye)
        belgeler = k[k["dahil"] == True]["belge_id"].tolist()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map="auto").eval()
    # Ön deneme: kısa bir metinde çalışmayan yöntem baştan çıkarılır (sütunlar belgeler arasında aynı kalsın)
    deneme = samanlik_oku(tok, args.samanlik.format(belge_id=belgeler[0]), 512)
    for y in list(yontemler):
        try:
            belge_isle(model, tok, deneme, [y], [256])
        except Exception as e:
            print(f"{y} çalışmadı, atlanıyor: {type(e).__name__}: {e}")
            yontemler.remove(y)

    os.makedirs(args.klasor, exist_ok=True)
    t0 = time.time()
    for j, belge in enumerate(belgeler, 1):
        yol = os.path.join(args.klasor, f"{belge}.csv.gz")
        if os.path.exists(yol):
            continue
        t = time.time()
        metin = samanlik_oku(tok, args.samanlik.format(belge_id=belge), args.baglam)
        d = belge_isle(model, tok, metin, yontemler, butceler)
        d.insert(0, "belge_id", belge)
        d.to_csv(yol, index=False, compression="gzip")
        ilk = f"{yontemler[0]}_{butceler[0]}"
        print(f"[{j}/{len(belgeler)}] {belge}: {len(d)} token, {time.time() - t:.1f} sn, "
              f"ortalama {ilk} = {d[ilk].mean():.3f}")

    print(f"bitti: {time.time() - t0:.0f} sn, en yüksek GPU bellek {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
