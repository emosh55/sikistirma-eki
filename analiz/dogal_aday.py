# B8 için doğal iğne adayları (KEŞİF, 27 Kasım; §34). CPU, model yok, ~1 dk.
# Keşif belgelerinin (veri/ham, TBMM 28/2-3; test samanlıkları değil) tam metninde, yönelme ya da ayrılma ekli bir
# kelimeden hemen sonra (en çok 2 kelime) bir hareket / aktarma fiili gelen cümleleri bulur. Çıktı elle seçilir:
# ekin -e <-> -den çevrilmesi iki anlamlı ve doğal cümle vermeli (kurumlara/kurumlardan aktarıldı gibi).
# Çalıştır: python analiz/dogal_aday.py  ->  sonuclar/dogal_aday.csv
import re
import pandas as pd

FIIL = re.compile(r"^(sevk|havale|transfer|iade|göç|nakl|nakil|gönder|aktar|taşı|getir|götür|ilet|yolla|yönlendir|"
                  r"ulaştır|dağıt|kaç|dön|gel|git|gid|çekil|tahliye|intikal)", re.I)
EK = re.compile(r"^[a-zçğıöşüâîû][a-zçğıöşüâîû]+(?:[ae]|[dt][ae]n)$")
BULUNMA = re.compile(r"[dt][ae]$")          # -de/-da (bulunma) değil
ISIM = re.compile(r"^(dönem|dönüş|gelir|gelec|gelen|gelenek|geliş|gider|giden|getiri|kaçak|taşıt|iletişim)")
DEYIM = re.compile(r"^(ortaya|meydana|gündeme|hayata|hizmete|akla|aklına|aklınıza|akıllara|duruma|harekete|devreye|"
                   r"görmezden|görmezlikten|olmaktan|yerine|plana|karşıya|dile|sahip|gözden|ileriye|geleceğe|bugüne|"
                   r"yüzden|buraya|oraya|şuraya|buradan|oradan|şuradan|nereye|nereden|anlamına|noktasına|konumuna|"
                   r"haline|hâline|seviyeye|aşamaya|sona|başa|üstesinden|peşe|zamana|tarihe)$")
k = pd.read_csv("veri/tbmm_kunye.csv")
sat = []
for b in sorted(k[k.dahil == True].belge_id):
    metin = open(f"veri/ham/{b}.txt", encoding="utf-8").read().replace("\n", " ")
    for m in re.finditer(r"[A-ZÇĞİÖŞÜ][^.!?]{20,400}[.!?]", metin):
        c = m.group()
        w = c.split()
        if not 8 <= len(w) <= 35:
            continue
        saf = [re.sub(r"[^\wçğıöşüâîû]", "", x.lower().replace("I", "ı").replace("İ", "i")) for x in w]
        for i in range(len(w) - 1):
            if not EK.match(saf[i]) or BULUNMA.search(saf[i]) or DEYIM.match(saf[i]) or w[i][0].isupper() or "’" in w[i] or "'" in w[i]:
                continue
            for j in (i + 1, i + 2):
                if j < len(w) and FIIL.match(saf[j]) and not ISIM.match(saf[j]):
                    sat.append(dict(belge_id=b, kelime=saf[i], fiil=saf[j], n_kelime=len(w), cumle=c.strip()))
                    break
d = pd.DataFrame(sat).drop_duplicates("cumle")
d.to_csv("sonuclar/dogal_aday.csv", index=False)
print(len(d), "aday cümle;", d.belge_id.nunique(), "belge")
print(d.fiil.str[:5].value_counts().head(20).to_dict())
