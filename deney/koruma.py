"""Soruyu görmeden çalışan koruma kuralları (H5'in devamı, keşif).

H5'te ayırt edici token'ı geri koymak kaybın yarısını, iğne cümlesinin tamamını geri koymak neredeyse tamamını
kurtardı. Burada yöntem hangi token'ın önemli olduğunu bilmiyor; yalnız metnin kendisine bakan kurallar:

    kelime     her kelimenin token'ları o kelimedeki en yüksek puanı alır (kelime bütün olarak tutulur ya da atılır)
    ekli       aynısı, yalnız hal eki (yönelme, ayrılma, bulunma) ya da olumsuzluk taşıyan kelimelerde (zeyrek)
    ekli_fiil  ekli + zaman eki taşıyan bütün fiiller (olumlu "edildi" de işaretlenir; olumsuzlukta iki yön)
    ek_token   ekli kelimelerde yalnız ekin başladığı token ve sonrası (kelimenin kuyruğu) en yüksek puanı alır

Hepsi bütçe eşit: puan değişir, tutulan token sayısı aynı kalır (topk). 5 Kasım ilk deneme: karar notu §21.
"""
import re

import torch

from ozellik import ZAMAN, Cozumleyici, kucuk

KELIME = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
ISARET = {"Dat", "Abl", "Loc", "Neg"}
KURALLAR = ("kelime", "ekli", "ekli_fiil", "ek_token")


class Isaretleyici:
    def __init__(self):
        self.coz = Cozumleyici()
        self.bilgi = {}

    def kelime_bilgisi(self, kelime):
        """(ekli mi, zaman eki var mı, işaretli ekin kelime içindeki başlangıcı ya da None)."""
        k = kucuk(kelime)
        if k not in self.bilgi:
            _, _, _, parcalar = self.coz(kelime)
            degil = k.startswith("değil")
            isaret = [pb for pb, _, mid in parcalar if mid in ISARET]
            zaman = any(mid in ZAMAN for _, _, mid in parcalar)
            self.bilgi[k] = (degil or bool(isaret), zaman, 0 if degil else (min(isaret) if isaret else None))
        return self.bilgi[k]

    def __call__(self, tok, metin, ids, cihaz):
        """metin: ids'in token'landığı tam bağlam yazısı. Döndürür: kelime_id (k_len, -1 = kelime değil) ve
        kural başına seçili token maskesi."""
        e = tok(metin, add_special_tokens=False, return_offsets_mapping=True)
        if e["input_ids"] != ids:
            raise ValueError("bağlam token'ları tam yazının token'larıyla aynı değil")
        kelimeler = [(m.start(), m.end(), m.group()) for m in KELIME.finditer(metin)]
        kel_no = [-1] * len(metin)
        for no, (b, s, _) in enumerate(kelimeler):
            for i in range(b, s):
                kel_no[i] = no
        kid, ekli, fiil, kuyruk = [], [], [], []
        for b, s in e["offset_mapping"]:
            no = next((kel_no[i] for i in range(b, s) if kel_no[i] >= 0), -1)
            kid.append(no)
            if no < 0:
                ekli.append(False); fiil.append(False); kuyruk.append(False)
                continue
            kb, ks, kel = kelimeler[no]
            e_, z_, ek_bas = self.kelime_bilgisi(kel)
            ekli.append(e_)
            fiil.append(e_ or z_)
            # ekin başladığı karakteri (ya da sonrasını) kapsayan token'lar
            kuyruk.append(e_ and ek_bas is not None and s > kb + ek_bas)
        t = lambda x: torch.tensor(x, device=cihaz)
        kid = t(kid)
        return kid, {"kelime": kid >= 0, "ekli": t(ekli), "ekli_fiil": t(fiil), "ek_token": t(kuyruk)}


def donustur(s, kural, kelime_id, maskeler):
    """s: (1, kafa, k_len) puan. Seçili token'lar kendi kelimelerindeki en yüksek puanı alır."""
    sec = maskeler[kural]
    if not sec.any():
        return s
    _, H, k_len = s.shape
    wid = torch.where(kelime_id >= 0, kelime_id, kelime_id.max() + 1)        # kelime dışı token'lar tek kovada
    W = int(wid.max()) + 1
    s = s.float()
    idx = wid.view(1, 1, -1).expand(1, H, -1)
    enb = torch.full((1, H, W), float("-inf"), device=s.device).scatter_reduce(2, idx, s, reduce="amax")
    return torch.where(sec.view(1, 1, -1), enb.gather(2, idx), s)
