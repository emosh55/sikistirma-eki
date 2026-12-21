"""İngilizce samanlık belgeleri: İngilizce Vikipedi'den 48 uzun makale (Türkçedeki 48 TBMM belgesinin karşılığı).

Kaynak: Hugging Face `wikimedia/wikipedia`, sürüm 20231101.en, ilk parquet dosyası (yalnız o indirilir).
Seçim (sabit, tohum 2026): başlığı "List of / Timeline of / Index of / Outline of" ile başlamayan, kısa satırları
(başlıklar, < 40 karakter) atıldıktan sonra en az 9000 token (model tokenizer'ı) ve en az 150 cümle sınırı (". ")
olan makaleler; bunlardan rastgele 48 tanesi. Belgeler veri/en_ham/en-00.txt ... en-47.txt (git'e girmez,
betikle yeniden üretilir), liste veri/en_belgeler.csv (git'e girer).

Çalıştır (kvp ortamında):  python deney/ingilizce_samanlik.py --model Qwen/Qwen3-8B
"""
import argparse
import csv
import os
import random

DEPO, SURUM = "wikimedia/wikipedia", "20231101.en"
ATLA = ("List of", "Timeline of", "Index of", "Outline of")


def temizle(metin):
    return "\n".join(s for s in metin.split("\n") if len(s.strip()) >= 40)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--en-az-token", type=int, default=9000)
    ap.add_argument("--aday", type=int, default=20000, help="dosyanın başından kaç makale taranır")
    ap.add_argument("--klasor", default="veri/en_ham")
    ap.add_argument("--liste", default="veri/en_belgeler.csv")
    args = ap.parse_args(argv)

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer

    dosyalar = sorted(f for f in HfApi().list_repo_files(DEPO, repo_type="dataset")
                      if f.startswith(SURUM + "/") and f.endswith(".parquet"))
    if not dosyalar:
        raise RuntimeError(f"{DEPO} içinde {SURUM} dosyası bulunamadı")
    yol = hf_hub_download(DEPO, dosyalar[0], repo_type="dataset")
    print("kaynak:", DEPO, dosyalar[0])
    tok = AutoTokenizer.from_pretrained(args.model)

    adaylar, taranan = [], 0
    for parti in pq.ParquetFile(yol).iter_batches(batch_size=1000, columns=["id", "url", "title", "text"]):
        for r in parti.to_pylist():
            taranan += 1
            if taranan > args.aday:
                break
            if r["title"].startswith(ATLA) or len(r["text"]) < 40000:
                continue
            metin = temizle(r["text"])
            if metin.count(". ") < 150:
                continue
            adaylar.append((r, metin))
        if taranan > args.aday:
            break
    random.Random(2026).shuffle(adaylar)

    secilen = []
    for r, metin in adaylar:
        n_tok = len(tok(metin, add_special_tokens=False)["input_ids"])
        if n_tok >= args.en_az_token:
            secilen.append((r, metin, n_tok))
        if len(secilen) == args.n:
            break
    if len(secilen) < args.n:
        raise RuntimeError(f"yalnız {len(secilen)} uygun makale bulundu ({args.n} gerekli)")

    os.makedirs(args.klasor, exist_ok=True)
    with open(args.liste, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["belge_id", "baslik", "url", "wiki_id", "token", "kaynak"])
        for i, (r, metin, n_tok) in enumerate(secilen):
            bid = f"en-{i:02d}"
            with open(os.path.join(args.klasor, bid + ".txt"), "w", encoding="utf-8") as g:
                g.write(metin)
            w.writerow([bid, r["title"], r["url"], r["id"], n_tok, f"{DEPO}/{dosyalar[0]}"])
    print(f"{len(secilen)} belge yazıldı ({taranan} makale tarandı, {len(adaylar)} aday) -> {args.liste}")


if __name__ == "__main__":
    main()
