"""Soruyu görmeden çalışan koruma kuralları (H5'in devamı, keşif).

H5'te ayırt edici token'ı geri koymak kaybın yarısını, iğne cümlesinin tamamını geri koymak neredeyse tamamını
kurtardı. Burada yöntem hangi token'ın önemli olduğunu bilmiyor; yalnız metnin kendisine bakan iki kural:

    kelime  her kelimenin token'ları o kelimedeki en yüksek puanı alır (kelime bütün olarak tutulur ya da atılır)
    ekli    aynısı, yalnız hal eki (yönelme, ayrılma, bulunma) ya da olumsuzluk taşıyan kelimelerde (zeyrek)

İkisi de bütçe eşit: puan değişir, tutulan token sayısı aynı kalır (topk).
"""
import re

import torch

from ozellik import Cozumleyici, kucuk

KELIME = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
ISARET = {"Dat", "Abl", "Loc", "Neg"}


class Isaretleyici:
    def __init__(self):
        self.coz = Cozumleyici()
        self.ekli_mi = {}

    def ekli(self, kelime):
        k = kucuk(kelime)
        if k not in self.ekli_mi:
            _, _, _, parcalar = self.coz(kelime)
            self.ekli_mi[k] = k.startswith("değil") or any(mid in ISARET for _, _, mid in parcalar)
        return self.ekli_mi[k]

    def __call__(self, tok, metin, ids, cihaz):
        """metin: ids'in token'landığı tam bağlam yazısı. Döndürür: kelime_id (k_len, -1 = kelime değil), ekli (k_len)."""
        e = tok(metin, add_special_tokens=False, return_offsets_mapping=True)
        if e["input_ids"] != ids:
            raise ValueError("bağlam token'ları tam yazının token'larıyla aynı değil")
        kelimeler = [(m.start(), m.end(), m.group()) for m in KELIME.finditer(metin)]
        kel_no = [-1] * len(metin)
        for no, (b, s, _) in enumerate(kelimeler):
            for i in range(b, s):
                kel_no[i] = no
        kid, ek = [], []
        for b, s in e["offset_mapping"]:
            no = next((kel_no[i] for i in range(b, s) if kel_no[i] >= 0), -1)
            kid.append(no)
            ek.append(no >= 0 and self.ekli(kelimeler[no][2]))
        return (torch.tensor(kid, device=cihaz), torch.tensor(ek, device=cihaz))


def donustur(s, kural, kelime_id, ekli):
    """s: (1, kafa, k_len) puan. Kelimedeki en yüksek puanı kelimenin bütün token'larına verir."""
    sec = (kelime_id >= 0) & (ekli if kural == "ekli" else True)
    if not sec.any():
        return s
    _, H, k_len = s.shape
    wid = torch.where(sec, kelime_id, kelime_id.max() + 1)                 # seçilmeyenler tek bir artık kovada
    W = int(wid.max()) + 1
    s = s.float()
    enb = torch.full((1, H, W), float("-inf"), device=s.device).scatter_reduce(
        2, wid.view(1, 1, -1).expand(1, H, -1), s, reduce="amax")
    return torch.where(sec.view(1, 1, -1), enb.gather(2, wid.view(1, 1, -1).expand(1, H, -1)), s)
