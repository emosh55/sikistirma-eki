"""TBMM Genel Kurul tutanaklarını indirir, konuşma metnini ayıklar ve veri/ham/{belge_id}.txt olarak yazar.

Yalnızca standart kütüphane kullanır (requests / BeautifulSoup gerekmez).

Örnek:
    python deney/tbmm_indir.py --liste veri/tbmm_url.txt

veri/tbmm_url.txt, her satırda bir birleşim: belge_id ve adres (ya da tarayıcıdan kaydedilmiş .htm dosyasının yolu)
    tbmm-28-045 https://...
    tbmm-28-046 indirilenler/birlesim46.htm
"""

import argparse
import re
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ATLA = {"script", "style", "noscript", "nav", "header", "footer", "head"}
BLOK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "td"}
# windows-1254 sayfası yanlış kodlamayla okunursa çıkan karakterler (Ý=İ, Þ=Ş, ð=ğ, ý=ı, þ=ş)
BOZUK = re.compile(r"[ÝÞðýþÃ]")


class Metin(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parcalar, self.derinlik = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ATLA:
            self.derinlik += 1
        elif tag in BLOK:
            self.parcalar.append("\n")

    def handle_endtag(self, tag):
        if tag in ATLA:
            self.derinlik = max(0, self.derinlik - 1)
        elif tag in BLOK:
            self.parcalar.append("\n")

    def handle_data(self, data):
        if not self.derinlik:
            self.parcalar.append(data)


def oku(kaynak):
    if re.match(r"https?://", kaynak):
        istek = urllib.request.Request(kaynak, headers={"User-Agent": "Mozilla/5.0 (ders projesi)"})
        with urllib.request.urlopen(istek, timeout=60) as r:
            return r.read()
    return Path(kaynak).read_bytes()


def coz(ham):
    m = re.search(rb'charset=["\']?([\w-]+)', ham[:3000], re.I)
    kodlar = ([m.group(1).decode()] if m else []) + ["utf-8", "windows-1254"]
    for kod in kodlar:
        try:
            metin = ham.decode(kod)
        except (UnicodeDecodeError, LookupError):
            continue
        if not BOZUK.search(metin):
            return metin, kod
    return ham.decode("windows-1254", errors="replace"), "windows-1254 (zorla)"


def temizle(html):
    p = Metin()
    p.feed(html)
    metin = "".join(p.parcalar).replace("\xa0", " ")
    metin = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", metin)  # satır sonunda bölünmüş kelimeler
    satirlar = []
    for s in metin.splitlines():
        s = re.sub(r"\s+", " ", s).strip()
        if len(s) < 3 or re.fullmatch(r"[\d\s./–-]+", s):  # boş satır, sayfa numarası
            continue
        if re.match(r"TBMM\s*B\s*:", s) or re.fullmatch(r"[A-ZÇĞİÖŞÜ .:]+\s*\d*", s) and len(s) < 40:
            continue  # sayfa başlığı (TBMM B: 45 12.3.2025 O: 1) ve kısa büyük harfli başlıklar
        satirlar.append(s)
    metin = "\n".join(satirlar)
    # İçindekiler kısmını at: konuşmalar ilk "Açılma Saati" satırından başlar.
    # ("BİRİNCİ OTURUM" başlığı kısa büyük harfli satır olduğu için yukarıda zaten atılıyor; ondan geriye
    # "OTURUM" aramak içindekilerdeki "OTURUM BAŞKANLARININ KONUŞMALARI" satırına denk geliyordu.)
    m = re.search(r"Açılma Saati", metin)
    if m:
        metin = metin[metin.rfind("\n", 0, m.start()) + 1:]
    return metin, bool(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--liste", default="veri/tbmm_url.txt")
    ap.add_argument("--cikti", default="veri/ham")
    args = ap.parse_args()

    Path(args.cikti).mkdir(parents=True, exist_ok=True)
    satirlar = [s.split(maxsplit=1) for s in open(args.liste, encoding="utf-8") if s.strip() and not s.startswith("#")]
    for i, (belge_id, kaynak) in enumerate(satirlar):
        if i and re.match(r"https?://", kaynak):
            time.sleep(1.5)
        html, kod = coz(oku(kaynak.strip()))
        metin, oturum = temizle(html)
        Path(args.cikti, f"{belge_id}.txt").write_text(metin, encoding="utf-8")
        tr = sum(metin.count(c) for c in "şğıŞĞİ")
        print(f"{belge_id}: {len(metin.split()):,} kelime, kodlama {kod}, Türkçe harf {tr:,}, "
              f"bozuk harf {len(BOZUK.findall(metin))}, oturum başı {'bulundu' if oturum else 'BULUNAMADI'}")
        print("   ", metin[:300].replace("\n", " / "))


if __name__ == "__main__":
    main()
