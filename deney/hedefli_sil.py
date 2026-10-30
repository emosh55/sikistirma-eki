"""Hedefli silme: tam önbellekten seçilen token'ları elle siler, modelin cevabının nasıl değiştiğine bakar.

Sıkıştırma yöntemi yok; neyin silineceğine biz karar veririz. Böylece ayırt edici bilginin önbellekte nerede
durduğu doğrudan görülür: yalnızca eki taşıyan parçalar mı, yoksa onlardan sonra gelen token'lar da mı taşıyor.

Koşullar (her çiftin her sürümü için):
    tam           hiçbir şey silinmez
    fark          iki sürümü birbirinden ayıran token'lar (satıldı: ıldı, satılmadı: ılm|ad|ı)
    govde         kritik kelimenin fark dışında kalan token'ları (satılmadı: sat)
    kelime        kritik kelimenin bütün token'ları
    fark_sonrasi  fark token'larından iğne cümlesinin sonuna kadar (nokta dahil)
    igne          iğne cümlesinin tamamı
    rastgele      fark kadar token, samanlıktan rastgele (iğne dışından); kontrol

Örnek:
    python deney/hedefli_sil.py --ciftler veri/pilot_ciftler.jsonl --cikti sonuclar/hedefli.csv
    python deney/hedefli_sil.py --katmanlar 0-11 --cikti sonuclar/hedefli_erken.csv
"""

import argparse
import csv
import json
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from dongu import igne_yerlestir, puanla, samanlik_oku, sohbet_parcalari, soru_metni, token_araligi

KOSULLAR = ["tam", "fark", "govde", "kelime", "fark_sonrasi", "igne", "rastgele"]
ALANLAR = ["cift_id", "kategori", "surum", "etiket", "kosul", "katmanlar", "silinen_sayi", "silinen_metin",
           "p_dogru", "p_secenek0", "kutle", "dogru_mu"]


def fark_araligi(tok, igne, karsi):
    """İki sürümün token dizilerinde farklı olan kısım, bu sürümün iğne cümlesinde karakter aralığı olarak."""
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


def kelime_araligi(cumle, k0):
    bas = cumle.rfind(" ", 0, k0) + 1
    son = cumle.find(" ", k0)
    son = len(cumle) if son == -1 else son
    return bas, son if cumle[son - 1] != "." else son - 1


def katman_listesi(metin, n):
    if not metin:
        return list(range(n))
    bas, son = (int(x) for x in metin.split("-"))
    return list(range(bas, son + 1))


@torch.no_grad()
def sor(model, cache, k_len, sorular, id_a, id_b):
    """Soruları sırayla sorar; her sorudan sonra önbelleği soru öncesi hâline geri keser."""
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
    return sonuclar


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ciftler", default="veri/pilot_ciftler.jsonl")
    ap.add_argument("--samanlik", default="veri/ham/{belge_id}.txt")
    ap.add_argument("--cikti", default="sonuclar/hedefli.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--baglam", type=int, default=8000)
    ap.add_argument("--kosullar", default=",".join(KOSULLAR))
    ap.add_argument("--katmanlar", default="", help="Silmenin uygulanacağı katmanlar, örn. 0-11 (boş: hepsi)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map="auto").eval()
    id_a, id_b = (tok.encode(h, add_special_tokens=False)[0] for h in ("A", "B"))
    katmanlar = katman_listesi(args.katmanlar, model.config.num_hidden_layers)
    kosullar = [k for k in args.kosullar.split(",") if k]

    satirlar = [json.loads(s) for s in open(args.ciftler, encoding="utf-8") if s.strip()]
    surumler = {(r["cift_id"], r["surum"]): r["igne"] for r in satirlar}
    os.makedirs(os.path.dirname(args.cikti) or ".", exist_ok=True)
    dosya = open(args.cikti, "w", encoding="utf-8", newline="")
    yazici = csv.DictWriter(dosya, fieldnames=ALANLAR)
    yazici.writeheader()

    samanliklar = {}
    t0 = time.time()
    for satir in satirlar:
        yol = args.samanlik.format(**satir)
        if yol not in samanliklar:
            samanliklar[yol] = samanlik_oku(tok, yol, args.baglam)
        metin, kar_bas = igne_yerlestir(samanliklar[yol], satir["igne"], satir["konum"])
        baglam_str, soru_eki = sohbet_parcalari(tok, metin)
        on = len(baglam_str) - len(metin)
        enc = tok(baglam_str, add_special_tokens=False, return_offsets_mapping=True)
        ofs = enc["offset_mapping"]
        igne_bas, igne_son = token_araligi(ofs, on, kar_bas, kar_bas + len(satir["igne"]))

        karsi = surumler[(satir["cift_id"], "v2" if satir["surum"] == "v1" else "v1")]
        fa = fark_araligi(tok, satir["igne"], karsi)
        fark = set(range(*token_araligi(ofs, on, kar_bas + fa[0], kar_bas + fa[1]))) if fa else set()
        k0 = fa[0] if fa else satir["kritik_aralik"][0]
        k0 += satir["igne"][k0] == " "  # kelime başı token'ı önündeki boşluğu da taşır
        kb, ks = kelime_araligi(satir["igne"], k0)
        kelime = set(range(*token_araligi(ofs, on, kar_bas + kb, kar_bas + ks)))
        rng = random.Random(f"{satir['cift_id']}-{satir['surum']}")
        disarisi = [i for i in range(20, len(ofs)) if not igne_bas <= i < igne_son]
        silinecek = {
            "tam": set(), "fark": fark, "govde": kelime - fark, "kelime": kelime | fark,
            "fark_sonrasi": set(range(min(fark), igne_son)) if fark else set(),
            "igne": set(range(igne_bas, igne_son)), "rastgele": set(rng.sample(disarisi, len(fark))),
        }

        ids = torch.tensor([enc["input_ids"]], device=model.device)
        k_len = ids.shape[1]
        cache = DynamicCache()
        model.model(input_ids=ids, past_key_values=cache)
        asil = [(cache.layers[i].keys, cache.layers[i].values) for i in range(len(cache))]
        s0, s1 = satir["secenekler"]
        sorular = [torch.tensor([tok.encode(soru_metni(satir["soru"], a, b) + soru_eki, add_special_tokens=False)],
                                device=model.device) for a, b in ((s0, s1), (s1, s0))]

        for kosul in kosullar:
            sil = silinecek[kosul]
            tut = torch.tensor([i for i in range(k_len) if i not in sil], device=model.device)
            for i, (k, v) in enumerate(asil):
                k2, v2 = (k[:, :, tut], v[:, :, tut]) if i in katmanlar and sil else (k, v)
                cache.layers[i].keys, cache.layers[i].values = k2, v2
            p_dogru, p0, kutle = puanla(sor(model, cache, k_len, sorular, id_a, id_b), satir["secenekler"], satir["dogru"])
            silinen_metin = ""
            if kosul != "rastgele" and len(sil) < 30:
                silinen_metin = "|".join(tok.decode([enc["input_ids"][i]]) for i in sorted(sil))
            yazici.writerow({
                "cift_id": satir["cift_id"], "kategori": satir["kategori"], "surum": satir["surum"],
                "etiket": satir["etiket"], "kosul": kosul, "katmanlar": args.katmanlar or "hepsi",
                "silinen_sayi": len(sil), "silinen_metin": silinen_metin, "p_dogru": round(p_dogru, 4),
                "p_secenek0": round(p0, 4), "kutle": round(kutle, 4), "dogru_mu": int(p_dogru > 0.5),
            })
            dosya.flush()
            print(f"{satir['cift_id']} {satir['surum']} {kosul:<12} sil={len(sil):<3} p_dogru={p_dogru:.3f} "
                  f"kütle={kutle:.2f} {silinen_metin}")
        del cache, asil
    dosya.close()
    print(f"bitti: {time.time() - t0:.0f} sn, en yüksek GPU bellek {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
