"""Duyarlılık: test çiftlerinden, bir sürümü eğitim/geliştirme bölümündeki bir cümleyle aynı olanlar çıkarılınca
H-A1 (hal > kök) ne oluyor? (14 Aralık, bağımsız değerlendirme; notlar/ana_altyapi.md §35.) Keşif analizi, Holm dışı.
14 test çifti (11 kök, 3 hal) eğitim/geliştirme bölümündeki bir hal ya da kök çiftiyle tek bir cümleyi paylaşıyor
(ör. "Yedek jeneratör hangardan alındı." eğitimde hal çifti ana-hal-020'de, testte kök çifti ana-kok-013'te).
Model bu cümlelerle eğitilmedi; soru, hipotezlerin bu ifadeler görülerek kurulup kurulmadığı ve sonucu taşıyıp taşımadığı.
    python analiz/ortak_cumle_duyarlilik.py
"""
import contextlib
import importlib
import io
import json
import sys

sys.path.insert(0, "analiz")
J = [json.loads(s) for s in open("veri/ana_ciftler_taslak.jsonl")]
gorulen = {r["igne"].strip() for r in J if r["bolum"] != "test"}
ORTAK = sorted({r["cift_id"] for r in J if r["bolum"] == "test" and r["igne"].strip() in gorulen})
print(f"Ortak cümleli test çifti: {len(ORTAK)}  ({', '.join(ORTAK)})")
haric = lambda x: ~x.cift_id.isin(ORTAK)  # noqa: E731

sys.argv = ["test_analiz.py", "sonuclar/test.csv"]
with contextlib.redirect_stdout(io.StringIO()):
    ta = importlib.import_module("test_analiz")
ta.hipotezler(aralik_A3=ta.ALT, baslik="Ön kayıtlı ölçü, bütün test çiftleri (rapordaki sonuç)")
ta.hipotezler(aralik_A3=ta.ALT, kosul=haric, baslik=f"Ön kayıtlı ölçü, {len(ORTAK)} ortak cümleli çift çıkarılınca")

sys.argv = ["tavan_ham_analiz.py", "sonuclar/tavan_ham.csv", "sonuclar/test.csv"]
with contextlib.redirect_stdout(io.StringIO()):
    th = importlib.import_module("tavan_ham_analiz")
th.w = th.w[haric(th.w)]
th.karsilastir(f"Yuvarlanmamış göreli ayrım kaybı, {len(ORTAK)} ortak cümleli çift çıkarılınca", "kayip_ham")
