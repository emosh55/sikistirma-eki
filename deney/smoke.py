import torch
from transformers import pipeline
from kvpress import SnapKVPress, StreamingLLMPress

pipe = pipeline("kv-press-text-generation", model="Qwen/Qwen3-8B", device_map="auto", dtype="auto")
tok = pipe.tokenizer

metin = open("veri/ham/tutanak.txt", encoding="utf-8").read()
samanlik = tok.decode(tok(metin)["input_ids"][:8000])
orta = samanlik.find(". ", len(samanlik) // 2) + 2
context = samanlik[:orta] + "Fatura mart ayında ödenmedi. " + samanlik[orta:]
question = "\nFatura mart ayında ödendi mi, ödenmedi mi? Tek kelimeyle cevap ver. /no_think"

kosullar = [
    ("tam", None),
    ("snapkv_0.5", SnapKVPress(compression_ratio=0.5)),
    ("snapkv_0.9", SnapKVPress(compression_ratio=0.9)),
    ("streaming_0.9", StreamingLLMPress(compression_ratio=0.9)),
]
for ad, press in kosullar:
    cevap = pipe(context, question=question, press=press, max_new_tokens=20)["answer"]
    print(ad, "->", cevap.strip())

print("token:", len(tok(context)["input_ids"]), "| en yüksek GPU bellek (GB):", round(torch.cuda.max_memory_allocated() / 1e9, 1))
