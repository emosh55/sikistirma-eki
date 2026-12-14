"""Doğrulama belgelerinin sıklık özelliklerini keşif belgelerinden sayar (14 Aralık, notlar/ana_altyapi.md §35).

deney/ozellik.py kelime ve token sıklığını işlediği klasörün kendi belgelerinden sayıyordu: doğrulama dosyasında
sıklıklar 48 doğrulama belgesinin hepsinden geliyordu. Hedef etiket kullanılmıyor, ama bir belgenin özelliği öbür
doğrulama belgelerinden bilgi taşıyor. Doğru kurulum: sayaç eğitim (keşif) belgelerinde kurulur, doğrulamaya sabit
uygulanır. Bu betik doğrulama dosyasında yalnız kelime_sikligi ve token_sikligi sütunlarını değiştirir.
    python analiz/siklik_kesif.py
"""
import glob
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, "deney")
from ozellik import KELIME, kucuk, metni_kur  # noqa: E402

kesif = [pd.read_csv(f, usecols=["belge_id", "belge_poz", "token_id", "metin", "kar_bas", "kar_son"],
                     keep_default_na=False) for f in sorted(glob.glob("sonuclar/token_kayit/*.csv.gz"))]
kel = Counter()
for d in kesif:
    kel.update(kucuk(m.group()) for m in KELIME.finditer(metni_kur(d)))
tok = Counter(t for d in kesif for t in d["token_id"])

dosya = "sonuclar/token_ozellik_dogrulama.csv.gz"
oz = pd.read_csv(dosya, keep_default_na=False, na_values=[""])
if "siklik_kaynagi" in oz:
    sys.exit("zaten keşif sıklıkları")
kayit = pd.concat([pd.read_csv(f, usecols=["belge_id", "belge_poz", "token_id"])
                   for f in sorted(glob.glob("sonuclar/token_kayit_dogrulama/*.csv.gz"))])
oz = oz.merge(kayit, on=["belge_id", "belge_poz"], how="left", validate="1:1")
eski_k, eski_t = oz.kelime_sikligi.copy(), oz.token_sikligi.copy()
w = oz.tur == "kelime"
oz.loc[w, "kelime_sikligi"] = oz.loc[w, "kelime"].map(lambda k: kel[kucuk(k)])
oz["token_sikligi"] = oz.token_id.map(lambda t: tok[t])
oz["siklik_kaynagi"] = "kesif"
print(f"kelime sıklığı değişen kelime token'ı: {int((oz.kelime_sikligi != eski_k)[w].sum())} / {int(w.sum())}; "
      f"keşifte hiç geçmeyen kelime token'ı: {int((oz.kelime_sikligi[w] == 0).sum())}; "
      f"keşifte hiç geçmeyen token: {int((oz.token_sikligi == 0).sum())} / {len(oz)}")
oz.drop(columns="token_id").to_csv(dosya, index=False, compression="gzip")
