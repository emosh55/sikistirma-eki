"""Ana deney: her bağlam için tek ön doldurma, çok yöntem × çok bütçe, üç seçenekli soru (6 sıra).

Neden tek ön doldurma yetiyor (kvpress 0.5.5 kaynak kodu okundu):
- BasePress.forward_hook bir katmanın önbelleğini, o katmanın dikkati TAM önbellekle hesaplandıktan sonra budar.
  Sonraki katmana giden gizli durum budamadan etkilenmez. Yani ön doldurmadaki gizli durumlar ve her yöntemin
  score() çıktısı, sıkıştırma olsa da olmasa da aynıdır.
- ScorerPress.compress: score() -> topk(compute_n_kept) -> anahtar ve değerlere gather. Burada her (yöntem, bütçe)
  için kvpress'in kendi press nesnesinin score()'u çağrılır, aynı topk alınır ve tam önbellekten aynı gather
  yapılır. Böylece budanmış önbellek kvpress'inkiyle aynı olur. Bu, analiz/k2_esdegerlik.ipynb'de bit düzeyinde
  sınanır (K2).
- StreamingLLM'in puanı bütçeye bağlı, ama burada zaten her bütçe için ayrı score() çağrılıyor.

Soru: "A) .. B) .. C) Metinde bu bilgi yok". Üç seçeneğin 3! = 6 sırasının hepsi sorulur; her sırada A+B+C'ye
bölünüp seçeneklere dağıtılır ve 6 sıranın ortalaması alınır. Harf ve konum yatkınlığı böylece ortalamada
birbirini götürür (Zheng ve ark. 2024, tam permütasyon). Sıra başına ayrıntı p_siralar sütununda.

Soru metnindeki kelime sırası da döndürülür (--soru-sirasi 2, varsayılan): "depoya mı yapıldı, depodan mı?" ve
"depodan mı yapıldı, depoya mı?". K2 kuru çalışmasında bilgi azalınca model soruda önce anılan seçeneğe kayıyordu
(Knorm'da karşı cevapların 38/43'ü, kök kontrolünde bile 11/12). Harf sırası bunu dengelemiyor, çünkü harfler
dönse de soru hep secenekler[0]'ı önce anıyordu. Toplam 2 × 6 = 12 soru; iki kalıbın ayrı ortalaması p_soru_sira'da.

--soru-bicimi cumle: seçenekler kelime değil iğnenin iki sürümünün tam cümlesi ("A) Sevkiyat depoya yapıldı.").
Soru metni seçenekleri anmaz, bu yüzden kelime sırası döndürmeye gerek kalmaz (6 soru). soru_sirasi.ipynb'de hal
ekinde tam önbellekte bile önce anılan seçenek yatkınlığı çıktığı için eklendi. soru_bicimi.ipynb'de (30 pilot çifti)
tam önbellekte hal eki p_dogru 0,76 -> 0,94, olumsuzluk 0,88 -> 0,95 oldu; 2 Kasım'dan beri varsayılan (A5).

Ölçülen tutulma oranları (katman × kafa ortalaması, bkz. README Bölüm 7):
    igne          iğne cümlesinin tüm token'ları
    kelime        cevabı taşıyan kelime (ör. depodan)
    ek            kelimenin, iki seçeneğin ortak öneki dışında kalan kısmı (ör. dan)
    fark          bu sürümü öbür sürümden ayıran token'lar (pilottaki fark_tutulan)
    fark_sonrasi  fark'ın başından cümle sonuna kadar, nokta dahil (D7, hedefli_sil ile aynı)
    sonrasi       yalnız fark'tan sonraki token'lar (fark hariç)

Örnek:
    python deney/ana.py --ciftler veri/pilot_ciftler_tbmm.jsonl --cikti sonuclar/ana_deneme.csv --sinir 4
    python deney/ana.py --ciftler veri/ana_ciftler.jsonl --konumlar bas,orta,son --cikti sonuclar/ana_qwen.csv
    python deney/ana.py --soru-once --butceler 512,256,128 --cikti sonuclar/ana_once.csv     (D9 kontrolü)
    python deney/ana.py --bolmeler normal,morfem --kategoriler hal_eki --cikti sonuclar/ana_morfem.csv
    python deney/ana.py --geri fark,rastgele,igne --yontemler snapkv,expected --cikti sonuclar/geri.csv   (H5)

--geri (H5, geri yükleme; varsayılan kapalı, kapalıyken çıktı eskisiyle aynı): her (yöntem, bütçe) için ek koşullar
"yontem+fark", "yontem+rastgele", "yontem+igne". Bütçe eşit: yöntemin tuttuğu token'lara, her katman ve kafada,
seçilen konumlar zorla eklenir; yer açmak için tutulanlardan en düşük puanlı olanlar çıkarılır (topk sırası).
    fark      iki sürümü ayıran token'lar (fark boşsa, ör. olumlu sürümde "değil" yok: cevap kelimesinin token'ları)
    rastgele  aynı sayıda, o kafada tutulmamış rastgele konum (iğne dışından); kontrol
    igne      iğne cümlesinin bütün token'ları (üst sınır)

--koruma kelime,ekli (keşif, varsayılan kapalı): soruyu görmeden koruma kuralları, koşul adı "yontem~kural";
puan kelime düzeyine çıkarılır, bütçe aynı (deney/koruma.py).
"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import zlib
import time
from importlib.metadata import version

import torch
import kvpress
from kvpress.presses.base_press import BasePress
from kvpress.utils import compute_n_kept
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from bolme import bol, igne_tokenleri
from dongu import igne_yerlestir, samanlik_oku, sohbet_parcalari

YONTEMLER = {
    "snapkv": "SnapKVPress", "knorm": "KnormPress", "expected": "ExpectedAttentionPress",
    "streaming": "StreamingLLMPress", "random": "RandomPress",
}
YOK = {"tr": "Metinde bu bilgi yok", "en": "The text does not contain this information"}
CUMLE_SORU = {"tr": "Metne göre aşağıdakilerden hangisi doğru?", "en": "According to the text, which of the following is true?"}
TALIMAT = {"tr": "Yalnızca A, B ya da C harfiyle cevap ver.", "en": "Answer only with the letter A, B or C."}
SORU = {"tr": "Soru", "en": "Question"}
# Seçenek sıraları: 0 = secenekler[0], 1 = secenekler[1], 2 = "yok". İlk ikisi pilottaki (uc_secenek.py) sıralar.
SIRALAR = {
    6: [(0, 1, 2), (1, 0, 2), (0, 2, 1), (1, 2, 0), (2, 0, 1), (2, 1, 0)],
    4: [(0, 1, 2), (1, 0, 2), (2, 0, 1), (2, 1, 0)],
    2: [(0, 1, 2), (1, 0, 2)],
}
ARALIKLAR = ["igne", "kelime", "ek", "fark", "fark_sonrasi", "sonrasi"]
ALANLAR = [
    "cift_id", "sablon_id", "kategori", "ek_turu", "fiil_yonu", "ses", "bolum", "surum", "etiket", "dil", "belge_id",
    "konum", "bolme", "soru_yeri", "soru_bicimi",
    "yontem", "butce", "butce_orani", "baglam_token", "kalan_token", "igne_bas", "igne_konum",
    "igne_tok", "kelime_tok", "ek_tok", "fark_tok", "parcalar", "log_p_igne", "log_p_kelime",
    *[f"{a}_tutulan" for a in ARALIKLAR], "fark_tam_tutulan", "fark_katman",
    "p_dogru", "p_karsi", "p_yok", "lp_dogru", "lp_karsi", "lp_yok", "kutle", "cevap", "p_siralar", "p_soru_sira", "serbest",
    "s0_samanlikta", "s1_samanlikta", "govde_samanlikta", "birlesik_ayni", "baglam_sure_sn",
    "kvpress", "transformers", "torch", "dikkat", "commit",
]


# ---------------------------------------------------------------- sıkıştırma


def press_yap(yontem, butce, k_len):
    """kvpress press'i; oran pilottaki gibi (dongu.press_kur), böylece compute_n_kept tam olarak `butce` verir."""
    yontem = re.split(r"[+~]", yontem)[0]
    if butce >= k_len:
        raise ValueError(f"bütçe {butce} bağlamdan ({k_len}) küçük olmalı")
    oran = 1 - (butce + 0.5) / k_len
    sinif = getattr(kvpress, YONTEMLER[yontem])
    return sinif(compression_ratio=oran, **({"seed": butce} if yontem == "random" else {}))


class CokluKayit(BasePress):
    """Ön doldurmada önbelleğe dokunmaz. Her katmanda, her (yöntem, bütçe) için kvpress'in tutacağı
    indeksleri ScorerPress.compress ile aynı şekilde hesaplayıp saklar."""

    def __init__(self, presler, koruma=None):
        self.presler = presler                       # {(yontem, butce): press}
        self.indeksler = {k: [] for k in presler}    # her katman için (1, kafa, n_kept), topk sırasıyla
        self.koruma = koruma                         # (kelime_id, ekli): "yontem~kural" koşulları için

    def post_init_from_model(self, model):
        for p in self.presler.values():
            p.post_init_from_model(model)

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        k_len = keys.shape[2]
        for k, p in self.presler.items():
            s = p.score(module, hidden_states, keys, values, attentions, kwargs)
            if "~" in k[0]:
                from koruma import donustur
                s = donustur(s, k[0].split("~")[1], *self.koruma)
            self.indeksler[k].append(s.topk(compute_n_kept(k_len, p.compression_ratio), dim=-1).indices)
        return keys, values


def onbellek_kur(cache, tam, indeksler=None):
    """Önbelleği tam hâline ya da indekslere göre budanmış hâline getirir (ScorerPress.compress'teki gather)."""
    for i, (k, v) in enumerate(tam):
        if indeksler is None:
            cache.layers[i].keys, cache.layers[i].values = k, v
        else:
            g = indeksler[i].unsqueeze(-1).expand(-1, -1, -1, k.shape[-1])
            cache.layers[i].keys = k.gather(2, g).contiguous()
            cache.layers[i].values = v.gather(2, g).contiguous()


@torch.no_grad()
def sor(model, cache, k_len, sorular, harfler, eos=None, serbest=0):
    """Her soru için A, B, C olasılıkları. Sorudan sonra önbellek eski uzunluğuna kırpılır.
    serbest > 0 ise ilk soruda model en çok `serbest` token'lık açgözlü (greedy) bir cevap da üretir."""
    sonuclar, uretilen = [], []
    for j, q in enumerate(sorular):
        uzunluklar = [cache.get_seq_length(i) for i in range(len(cache))]
        pos = torch.arange(k_len, k_len + q.shape[1], device=model.device).unsqueeze(0)
        cikis = model(input_ids=q, past_key_values=cache, position_ids=pos, logits_to_keep=1)
        lp = cikis.logits[0, -1].float().log_softmax(-1)
        # exp çift hassasiyette: float32'de 1e-38'in altı 0'a iniyordu (tavan incelemesi, 24 Kasım)
        sonuclar.append([math.exp(lp[h].item()) for h in harfler])
        if serbest and j == 0:
            t, p = lp.argmax().view(1, 1), k_len + q.shape[1]
            for _ in range(serbest):
                if t.item() == eos:
                    break
                uretilen.append(t.item())
                c = model(input_ids=t, past_key_values=cache, position_ids=torch.tensor([[p]], device=model.device),
                          logits_to_keep=1)
                t, p = c.logits[0, -1].argmax().view(1, 1), p + 1
        for i, n in enumerate(uzunluklar):
            cache.layers[i].keys = cache.layers[i].keys[:, :, :n]
            cache.layers[i].values = cache.layers[i].values[:, :, :n]
    return sonuclar, uretilen


def tutulma(indeksler, k_len, araliklar):
    """İndekslerden tutulma oranları. araliklar: {ad: (bas, son) ya da None}, mutlak token konumları."""
    idx = torch.cat(indeksler, 0)                                   # (katman, kafa, n_kept)
    m = torch.zeros(idx.shape[0], idx.shape[1], k_len, device=idx.device).scatter_(2, idx, 1.0)
    r = {}
    for a in ARALIKLAR:
        ar = araliklar[a]
        r[f"{a}_tutulan"] = round(m[:, :, ar[0]:ar[1]].mean().item(), 4) if ar else ""
    f = araliklar["fark"]
    r["fark_tam_tutulan"] = round(m[:, :, f[0]:f[1]].amin(-1).mean().item(), 4) if f else ""
    r["fark_katman"] = "|".join(f"{x:.2f}" for x in m[:, :, f[0]:f[1]].mean((1, 2)).tolist()) if f else ""
    return r


def geri_uygula(indeksler, tur, araliklar, k_len, tohum):
    """H5: tutulan indekslere (katman başına (1, kafa, n), topk sırasıyla) seçilen konumları zorla ekler; n sabit kalır,
    yer açmak için en düşük puanlılar (listenin sonu) çıkar. tur: fark, rastgele, igne."""
    hedef = araliklar["fark"] or araliklar["kelime"]
    if tur == "igne":
        hedef = araliklar["igne"]
    f = hedef[1] - hedef[0]
    cihaz = indeksler[0].device
    F = torch.arange(hedef[0], hedef[1], device=cihaz)
    igne = araliklar["igne"]
    uretec = torch.Generator().manual_seed(tohum)
    yeni = []
    for idx in indeksler:
        _, H, n = idx.shape
        assert f < n, "geri konulacak token sayısı bütçeden küçük olmalı"
        if tur == "rastgele":                # kafa başına: o kafada tutulmamış, iğne dışı f konum
            tutulan = torch.zeros(H, k_len, dtype=torch.bool, device=cihaz).scatter_(1, idx[0], True)
            tutulan[:, igne[0]:igne[1]] = True
            gurultu = torch.rand(H, k_len, generator=uretec).to(cihaz).masked_fill(tutulan, 2.0)
            Fh = gurultu.topk(f, dim=1, largest=False).indices.unsqueeze(0)           # (1, H, f)
        else:
            Fh = F.view(1, 1, f).expand(1, H, f)
        # Fh'de olmayanlar önde, kendi (puan) sıralarıyla kalır; ilk n - f tanesi tutulur
        var = (idx.unsqueeze(-1) == Fh.unsqueeze(-2)).any(-1)                         # (1, H, n)
        sira = torch.sort(var.to(torch.int8), dim=-1, stable=True).indices
        yeni.append(torch.cat([Fh, idx.gather(-1, sira)[..., :n - f]], dim=-1))
    return yeni


@torch.no_grad()
def baglam_isle(model, birimler, kosullar, harfler, eos=None, serbest=0, logp_aralik=None, geri=None, koruma=None):
    """Bir bağlamın bütün koşulları.

    birimler: [(önek_ids, [soru_ids, ...])]. Soru sonra: tek birim (bağlam, bütün sorular). Soru önce: sıra başına bir birim
              (bağlam + soru, [asistan başlangıcı]).
    kosullar: [("tam", None), (yontem, butce), ...]
    Döndürür: {kosul: {"olas": [[pA, pB, pC], ...], "kalan": int, "indeksler": [...], "serbest": [...]}},
              ve logp_aralik verilmişse ilk birimin ön doldurmasından o aralıkların log olasılıkları.
    İndeksler (tutulma oranları için) ilk birimden alınır; soru önce kipinde bu, ilk soru sırasının ön doldurmasıdır.
    geri: {"araliklar": ..., "tohum": int}; "yontem+tur" koşulları için (H5, geri_uygula).
    """
    sonuc = {k: {"olas": [], "serbest": []} for k in kosullar}
    log_p = None
    for b, (onek, sorular) in enumerate(birimler):
        k_len = onek.shape[1]
        taban = {(k[0].split("+")[0], k[1]) for k in kosullar if k[0] != "tam"}
        kayit = CokluKayit({k: press_yap(*k, k_len) for k in sorted(taban)}, koruma)
        cache = DynamicCache()
        with kayit(model):
            h = model.model(input_ids=onek, past_key_values=cache).last_hidden_state
        if b == 0 and logp_aralik:
            # Modelin iğneyi (bu bölmeyle) ne kadar beklenmedik bulduğu; ön doldurma çıktısından, ek ileri geçiş yok
            log_p = {}
            for ad, ar in logp_aralik.items():
                if ar:
                    lp = model.lm_head(h[0, ar[0] - 1:ar[1] - 1]).float().log_softmax(-1)
                    log_p[ad] = round(lp.gather(1, onek[0, ar[0]:ar[1], None]).sum().item(), 3)
        del h
        tam = [(l.keys, l.values) for l in cache.layers]
        for k in kosullar:
            if "+" in k[0]:
                y, tur = k[0].split("+")
                kayit.indeksler[k] = geri_uygula(kayit.indeksler[(y, k[1])], tur, geri["araliklar"], k_len,
                                                 geri["tohum"] + k[1])
        for k in kosullar:
            onbellek_kur(cache, tam, None if k[0] == "tam" else kayit.indeksler[k])
            sonuc[k]["kalan"] = cache.get_seq_length()
            olas, uretilen = sor(model, cache, k_len, sorular, harfler, eos, serbest if b == 0 else 0)
            sonuc[k]["olas"] += olas
            if b == 0:
                sonuc[k]["serbest"] = uretilen
                sonuc[k]["k_len"] = k_len
                sonuc[k]["indeksler"] = None if k[0] == "tam" else kayit.indeksler[k]
        onbellek_kur(cache, tam, None)
        del cache, tam, kayit
    return sonuc, log_p


# ---------------------------------------------------------------- soru ve puanlama


def soru_metni(soru, secenekler, dil="tr"):
    satirlar = "\n".join(f"{h}) {s}" for h, s in zip("ABC", secenekler))
    return f"\n\n{SORU[dil]}: {soru}\n{satirlar}\n{TALIMAT[dil]}"


def soru_ters(soru, s0, s1):
    """Sorudaki iki seçeneğin yerini, arkalarındaki soru ekiyle birlikte değiştirir:
    "Sevkiyat depoya mı yapıldı, depodan mı?" -> "Sevkiyat depodan mı yapıldı, depoya mı?"
    Soru eki (mı/mi/mu/mü) ünlü uyumuyla kelimeye bağlı, bu yüzden kelimeyle birlikte taşınır. Uzun seçenek önce
    aranır ("hazır değil" içindeki "hazır" ayrıca sayılmasın diye)."""
    secenekler = sorted([s0, s1], key=len, reverse=True)
    desen = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, secenekler)) + r")(?!\w)(\s+m[ıiuü](?!\w))?")
    bulunan = list(desen.finditer(soru))
    if sorted(m.group(1) for m in bulunan) != sorted([s0, s1]):
        raise ValueError(f"soru_ters: iki seçenek soruda birer kez geçmeli: {soru!r} {[s0, s1]}")
    a, b = bulunan
    return soru[:a.start()] + b.group(0) + soru[a.end():b.start()] + a.group(0) + soru[b.end():]


def puanla_kaliplar(olas, siralar, dogru_i, n_kalip):
    """olas: n_kalip soru kalıbı × len(siralar) sıra. Hepsinin ortalaması + kalıp başına [p_dogru, p_karsi, p_yok]."""
    n = len(siralar)
    p = puanla(olas, siralar * n_kalip, dogru_i)
    kalip = [puanla(olas[i * n:(i + 1) * n], siralar, dogru_i) for i in range(n_kalip)]
    p["p_soru_sira"] = json.dumps([[q["p_dogru"], q["p_karsi"], q["p_yok"]] for q in kalip])
    return p


def puanla(olas, siralar, dogru_i):
    """olas[j] = j. sıradaki [pA, pB, pC]; siralar[j][h] = h. harfteki seçenek (0, 1, 2 = yok).
    Her sıra A+B+C'ye bölünür, seçeneklere dağıtılır, sıraların ortalaması alınır."""
    toplam, detay, kutle = [0.0, 0.0, 0.0], [], 0.0
    for harf_p, sira in zip(olas, siralar):
        t = max(sum(harf_p), 1e-30)
        kutle += t
        p = [0.0, 0.0, 0.0]
        for ph, secenek in zip(harf_p, sira):
            p[secenek] = ph / t
        toplam = [x + y for x, y in zip(toplam, p)]
        detay.append([round(p[dogru_i], 3), round(p[1 - dogru_i], 3), round(p[2], 3)])
    n = len(siralar)
    p = [x / n for x in toplam]
    p_dogru, p_karsi, p_yok = p[dogru_i], p[1 - dogru_i], p[2]
    cevap = max([("dogru", p_dogru), ("karsi", p_karsi), ("yok", p_yok)], key=lambda x: x[1])[0]
    # lp_*: yuvarlanmamış log olasılık (tavan incelemesi, 24 Kasım). p_* sütunları eskisi gibi 4 basamak.
    lp = {f"lp_{a}": (repr(math.log(v)) if v > 0 else "") for a, v in [("dogru", p_dogru), ("karsi", p_karsi), ("yok", p_yok)]}
    return {**lp, "p_dogru": round(p_dogru, 4), "p_karsi": round(p_karsi, 4), "p_yok": round(p_yok, 4),
            "kutle": round(kutle / n, 4), "cevap": cevap, "p_siralar": json.dumps(detay)}


# ---------------------------------------------------------------- bağlam kurma


def fark_bul(a, b):
    """İki token dizisinin farklı olan orta kısmı, a içinde (bas, son). bas == son: a'da farklı token yok, b'de
    araya token girmiş (ör. morfem bölmede ödendi -> öden|di, ödenmedi -> öden|me|di; v1'de fark boş)."""
    n = min(len(a), len(b))
    bas = 0
    while bas < n and a[bas] == b[bas]:
        bas += 1
    son = 0
    while son < n - bas and a[-1 - son] == b[-1 - son]:
        son += 1
    return bas, max(bas, len(a) - son)


def igne_parcalari(tok, igne, kelime, karsi, bolme, govde=None):
    """bolme.igne_tokenleri; ek boşsa (ör. "hazır" / "hazır değil") ek aralığı None olur."""
    _, ekler = bol(kelime, karsi, govde)
    if "".join(ekler).strip("'"):
        return igne_tokenleri(tok, igne, kelime, karsi, bolme, govde)
    if bolme != "normal":
        raise ValueError(f"{kelime!r}: ek boş, {bolme} bölme yapılamaz")
    j = igne.index(kelime)
    e = tok(" " + igne, add_special_tokens=False, return_offsets_mapping=True)
    kt = [i for i, (b, s) in enumerate(e["offset_mapping"]) if s > 1 + j and b < 1 + j + len(kelime)]
    parcalar = "|".join(tok.decode([e["input_ids"][i]]) for i in kt)
    return e["input_ids"], (kt[0], kt[-1] + 1), None, parcalar


def kucuk(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def samanlik_sayim(samanlik, s0, s1):
    """Seçenek kelimeleri (ve ortak gövdeleri) iğnesiz samanlıkta kaç kez geçiyor (README H3 samanlık kontrolü)."""
    m = kucuk(samanlik)
    say = lambda w: len(re.findall(rf"(?<!\w){re.escape(kucuk(w))}(?!\w)", m))
    a, b = kucuk(s0).replace("'", ""), kucuk(s1).replace("'", "")
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    govde = len(re.findall(rf"(?<!\w){re.escape(a[:i])}", m)) if i >= 3 else ""
    return {"s0_samanlikta": say(s0), "s1_samanlikta": say(s1), "govde_samanlikta": govde}


def baglam_kur(tok, samanlik, satir, karsi_satir, bolme, konum):
    """İğneyi samanlığa koyar ve token'lar. İğnenin önü, iğne ve arkası ayrı token'lanıp birleştirilir
    (bolme.py ile aynı): iğne token'ları her bölmede tam olarak kontrol edilir."""
    igne = satir["igne"]
    s0, s1 = satir["secenekler"]
    kelime = satir["dogru"]
    karsi = s1 if kelime == s0 else s0
    metin, kar_bas = igne_yerlestir(samanlik, igne, konum)
    baglam_str, soru_eki = sohbet_parcalari(tok, metin)
    on = len(baglam_str) - len(metin)
    assert baglam_str[on + kar_bas - 1] == " ", "iğneden önce boşluk bekleniyor"
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    once_ids = enc(baglam_str[:on + kar_bas - 1])
    sonra_ids = enc(baglam_str[on + kar_bas + len(igne):])
    govde = satir.get("govde")
    igne_ids, kel, ek, parcalar = igne_parcalari(tok, igne, kelime, karsi, bolme, govde)
    fark = None
    if karsi_satir is not None:
        karsi_ids = igne_parcalari(tok, karsi_satir["igne"], karsi_satir["dogru"], kelime, bolme, govde)[0]
        fark = fark_bul(igne_ids, karsi_ids)
    n0, n1 = len(once_ids), len(once_ids) + len(igne_ids)
    kaydir = lambda r: (n0 + r[0], n0 + r[1]) if r and r[0] < r[1] else None
    araliklar = {
        "igne": (n0, n1), "kelime": kaydir(kel), "ek": kaydir(ek), "fark": kaydir(fark),
        # fark boşsa (araya giren ek öbür sürümde) aralık, ekin gireceği yerden başlar
        "fark_sonrasi": kaydir((fark[0], len(igne_ids))) if fark else None,
        "sonrasi": kaydir((fark[1], len(igne_ids))) if fark else None,
    }
    ids = once_ids + igne_ids + sonra_ids
    return {
        "ids": ids, "araliklar": araliklar, "parcalar": parcalar, "soru_eki": soru_eki,
        "birlesik_ayni": int(ids == enc(baglam_str)) if bolme == "normal" else "", "baglam_str": baglam_str,
    }


# ---------------------------------------------------------------- kayıt


def surum_bilgisi(model):
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        kirli = subprocess.run(["git", "status", "--porcelain", "deney"], capture_output=True, text=True).stdout.strip()
        commit += "+degisik" if kirli else ""
    except OSError:
        commit = ""
    return {"kvpress": version("kvpress"), "transformers": version("transformers"), "torch": torch.__version__,
            "dikkat": model.config._attn_implementation, "commit": commit}


def main(argv=None, model=None):
    """argv: komut satırı yerine liste (notebook'tan çağırmak için); model: yüklü model (yeniden yüklememek için)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ciftler", default="veri/pilot_ciftler_tbmm.jsonl")
    ap.add_argument("--samanlik", default="veri/ham/{belge_id}.txt")
    ap.add_argument("--cikti", default="sonuclar/ana_deneme.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--baglam", type=int, default=8000)
    ap.add_argument("--kategoriler", default="", help="virgülle; boşsa hepsi")
    ap.add_argument("--bolumler", default="", help="virgülle (egitim,gelistirme,test); boşsa hepsi")
    ap.add_argument("--konumlar", default="dosya", help="'dosya' = satırdaki konum; ya da bas,orta,son")
    ap.add_argument("--yontemler", default="snapkv,expected,knorm,streaming")
    ap.add_argument("--butceler", default="7168,6144,5120,4096,3072,2048")
    ap.add_argument("--bolmeler", default="normal", help="normal,morfem,minimal")
    ap.add_argument("--siralar", type=int, default=6, choices=sorted(SIRALAR))
    ap.add_argument("--soru-sirasi", type=int, default=2, choices=[1, 2],
                    help="2: soru metnindeki kelime sırası da döndürülür (12 soru); 1: yalnız orijinal soru")
    ap.add_argument("--soru-bicimi", default="cumle", choices=["kelime", "cumle"],
                    help="kelime: 'depoya mı, depodan mı?'; cumle: seçenekler iğnenin iki sürümünün tam cümlesi")
    ap.add_argument("--soru-once", action="store_true", help="soru bağlamla birlikte sıkıştırılır (D9 kontrolü)")
    ap.add_argument("--streaming-her-konum", action="store_true", help="D6: varsayılan StreamingLLM yalnız son konumda")
    ap.add_argument("--serbest", type=int, default=0, help="ilk soru sırasında en çok N token'lık serbest cevap")
    ap.add_argument("--ignesiz", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sinir", type=int, default=0, help="yalnız ilk N satır (kuru çalışma)")
    ap.add_argument("--geri", default="", help="H5 geri yükleme: fark,rastgele,igne (boşsa kapalı)")
    ap.add_argument("--geri-yontemler", default="snapkv,expected", help="--geri ve --koruma hangi yöntemlere")
    ap.add_argument("--koruma", default="", help="keşif: kelime,ekli,ekli_fiil,ek_token,rastgele (boşsa kapalı)")
    args = ap.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(args.model)
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map="auto").eval()
    harfler = []
    for h in "ABC":
        i = tok.encode(h, add_special_tokens=False)
        assert len(i) == 1, f"{h} tek token olmalı"
        harfler.append(i[0])
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    bilgi = surum_bilgisi(model)
    print("sürümler:", bilgi)

    tum = [json.loads(s) for s in open(args.ciftler, encoding="utf-8") if s.strip()]
    surumler = {(r["cift_id"], r["surum"]): r for r in tum}
    kategoriler = set(args.kategoriler.split(",")) - {""}
    bolumler = set(args.bolumler.split(",")) - {""}
    satirlar = [r for r in tum if (not kategoriler or r["kategori"] in kategoriler)
                and (not bolumler or r.get("bolum") in bolumler)]
    if args.sinir:
        satirlar = satirlar[:args.sinir]
    yontemler = [y for y in args.yontemler.split(",") if y]
    butceler = [int(b) for b in args.butceler.split(",") if b]
    siralar = SIRALAR[args.siralar]
    geri_turler = [g for g in args.geri.split(",") if g]
    koruma_turler = [g for g in args.koruma.split(",") if g]
    assert set(koruma_turler) <= {"kelime", "ekli", "ekli_fiil", "ek_token", "rastgele"}, args.koruma
    geri_yontem = set(args.geri_yontemler.split(",")) if geri_turler or koruma_turler else set()
    if koruma_turler:
        if args.soru_once or args.bolmeler != "normal":
            raise ValueError("--koruma yalnız soru sonra ve normal bölmeyle")
        from koruma import Isaretleyici
        isaretleyici = Isaretleyici()
    assert set(geri_turler) <= {"fark", "rastgele", "igne"}, args.geri
    if geri_turler and args.soru_once:
        raise ValueError("--geri soru önce kipinde yok")
    soru_yeri = "once" if args.soru_once else "sonra"

    os.makedirs(os.path.dirname(args.cikti) or ".", exist_ok=True)
    with open(args.cikti + ".meta.json", "a", encoding="utf-8") as f:
        f.write(json.dumps({"zaman": time.strftime("%Y-%m-%d %H:%M"), **bilgi, "gpu": torch.cuda.get_device_name(),
                            "argumanlar": vars(args), "siralar": siralar}, ensure_ascii=False) + "\n")
    yapilan = set()
    if os.path.exists(args.cikti):
        for r in csv.DictReader(open(args.cikti, encoding="utf-8")):
            yapilan.add((r["cift_id"], r["surum"], r["konum"], r["bolme"], r["soru_yeri"], r["soru_bicimi"], r["yontem"],
                         r["butce"]))
    yeni = not os.path.exists(args.cikti) or os.path.getsize(args.cikti) == 0
    if not yeni:
        with open(args.cikti, encoding="utf-8") as f:
            baslik = next(csv.reader(f))
        if baslik != ALANLAR:
            raise ValueError(f"{args.cikti} eski sütunlarla yazılmış; yeni bir --cikti ver")
    dosya = open(args.cikti, "a", encoding="utf-8", newline="")
    yazici = csv.DictWriter(dosya, fieldnames=ALANLAR)
    if yeni:
        yazici.writeheader()

    tensor = lambda x: torch.tensor([x], device=model.device)
    samanliklar = {}
    t0 = time.time()
    for j, satir in enumerate(satirlar, 1):
        yol = satir.get("samanlik") or args.samanlik.format(**satir)
        if yol not in samanliklar:
            samanliklar[yol] = samanlik_oku(tok, yol, args.baglam)
        samanlik = samanliklar[yol]
        dil = satir.get("dil", "tr")
        s0, s1 = satir["secenekler"]
        dogru_i = 0 if satir["dogru"] == s0 else 1
        karsi_satir = surumler.get((satir["cift_id"], "v2" if satir["surum"] == "v1" else "v1"))
        if args.soru_bicimi == "cumle":
            if karsi_satir is None:
                raise ValueError(f"{satir['cift_id']}: cumle biçimi için öbür sürüm gerekli")
            cumle = [satir["igne"] if i == dogru_i else karsi_satir["igne"] for i in (0, 1)]
            secenek_metni, kaliplar = [*cumle, YOK[dil]], [CUMLE_SORU[dil]]
        else:
            secenek_metni = [s0, s1, YOK[dil]]
            kaliplar = [satir["soru"]] + ([soru_ters(satir["soru"], s0, s1)] if args.soru_sirasi == 2 else [])
        sorular_metin = [soru_metni(q, [secenek_metni[i] for i in sira], dil) for q in kaliplar for sira in siralar]
        puan = lambda olas: puanla_kaliplar(olas, siralar, dogru_i, len(kaliplar))
        ortak = {k: satir.get(k, "") for k in ("cift_id", "sablon_id", "kategori", "ek_turu", "fiil_yonu", "ses", "bolum",
                                               "surum", "etiket", "dil", "belge_id")}
        ortak.update(samanlik_sayim(samanlik, s0, s1), **bilgi, soru_yeri=soru_yeri, soru_bicimi=args.soru_bicimi)

        # İğnesiz kontrol: çift başına bir kez, tam önbellek, soru sonra. Beklenen cevap: yok.
        anahtar = (satir["cift_id"], "", "", "", "sonra", args.soru_bicimi, "ignesiz", "")
        if args.ignesiz and not args.soru_once and anahtar not in yapilan:
            yapilan.add(anahtar)
            baglam_str, soru_eki = sohbet_parcalari(tok, samanlik)
            ids0 = tensor(tok.encode(baglam_str, add_special_tokens=False))
            sorular = [tensor(tok.encode(q + soru_eki, add_special_tokens=False)) for q in sorular_metin]
            t = time.time()
            s, _ = baglam_isle(model, [(ids0, sorular)], [("tam", None)], harfler, eos, args.serbest)
            r = s[("tam", None)]
            yazici.writerow({**ortak, "surum": "", "etiket": "", "konum": "", "bolme": "", "soru_yeri": "sonra",
                             "yontem": "ignesiz", "butce": "", "baglam_token": ids0.shape[1], "kalan_token": r["kalan"],
                             **puan(r["olas"]), "serbest": tok.decode(r["serbest"]),
                             "baglam_sure_sn": round(time.time() - t, 2)})
            dosya.flush()

        if args.konumlar == "dosya" and not satir.get("konum"):
            raise ValueError(f"{satir['cift_id']}: satırda konum yok; --konumlar bas,orta,son ver")
        konumlar = [satir["konum"]] if args.konumlar == "dosya" else args.konumlar.split(",")
        for konum in konumlar:
            ys = [y for y in yontemler if y != "streaming" or konum == "son" or args.streaming_her_konum]
            for bolme in args.bolmeler.split(","):
                kosullar = [("tam", None)] + [(y, b) for y in ys for b in butceler]
                kosullar += [(f"{y}+{g}", b) for y in ys if y in geri_yontem for g in geri_turler for b in butceler]
                kosullar += [(f"{y}~{g}", b) for y in ys if y in geri_yontem for g in koruma_turler for b in butceler]
                anahtarlar = {k: (satir["cift_id"], satir["surum"], konum, bolme, soru_yeri, args.soru_bicimi, k[0],
                                  str(k[1] or ""))
                              for k in kosullar}
                if all(a in yapilan for a in anahtarlar.values()):
                    continue
                t = time.time()
                b = baglam_kur(tok, samanlik, satir, karsi_satir, bolme, konum)
                ids, ar = b["ids"], b["araliklar"]
                k_len = len(ids)
                if args.soru_once:
                    eki = tensor(tok.encode(b["soru_eki"], add_special_tokens=False))
                    birimler = [(tensor(ids + tok.encode(q, add_special_tokens=False)), [eki]) for q in sorular_metin]
                else:
                    birimler = [(tensor(ids), [tensor(tok.encode(q + b["soru_eki"], add_special_tokens=False))
                                               for q in sorular_metin])]
                kosullar = [k for k in kosullar if k[1] is None or k[1] < k_len]
                logp_aralik = {"igne": ar["igne"], "kelime": ar["kelime"]}
                geri = {"araliklar": ar, "tohum": zlib.crc32(f"{satir['cift_id']}|{satir['surum']}|{konum}".encode())}
                kor = isaretleyici(tok, b["baglam_str"], ids, model.device) if koruma_turler else None
                sonuc, log_p = baglam_isle(model, birimler, kosullar, harfler, eos, args.serbest, logp_aralik, geri, kor)
                sure = round(time.time() - t, 2)
                ozet = []
                for k in kosullar:
                    if anahtarlar[k] in yapilan:
                        continue
                    r = sonuc[k]
                    tut = (tutulma(r["indeksler"], r["k_len"], ar) if r["indeksler"] is not None else
                           {**{f"{a}_tutulan": 1.0 if ar[a] else "" for a in ARALIKLAR},
                            "fark_tam_tutulan": 1.0 if ar["fark"] else "", "fark_katman": ""})
                    p = puan(r["olas"])
                    yazici.writerow({
                        **ortak, "konum": konum, "bolme": bolme, "yontem": k[0], "butce": k[1] or "",
                        "butce_orani": round(k[1] / k_len, 4) if k[1] else 1.0, "baglam_token": k_len,
                        "kalan_token": r["kalan"], "igne_bas": ar["igne"][0], "igne_konum": round(ar["igne"][0] / k_len, 4),
                        **{f"{a}_tok": (ar[a][1] - ar[a][0]) if ar[a] else "" for a in ("igne", "kelime", "ek", "fark")},
                        "parcalar": b["parcalar"], "log_p_igne": log_p.get("igne", ""),
                        "log_p_kelime": log_p.get("kelime", ""), **tut, **p,
                        "serbest": tok.decode(r["serbest"]), "birlesik_ayni": b["birlesik_ayni"], "baglam_sure_sn": sure,
                    })
                    ozet.append(f"{k[0]}{k[1] or ''}={p['cevap'][0]}")
                dosya.flush()
                print(f"[{j}/{len(satirlar)}] {satir['cift_id']} {satir['surum']} {konum} {bolme}: {sure:.1f} sn | "
                      + " ".join(ozet))

    dosya.close()
    print(f"bitti: {time.time() - t0:.0f} sn, en yüksek GPU bellek {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
