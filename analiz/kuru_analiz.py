# Kuru koşu (eğitim + geliştirme) keşif analizi; çalıştır: python analiz/kuru_analiz.py (repo kökünden)
import pandas as pd, numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
d=pd.read_csv('sonuclar/kuru_kosu.csv', low_memory=False)
d=d[d.yontem!='ignesiz'].copy()
d['grup']=np.select([d.ek_turu=='e/den', d.kategori=='olumsuzluk', d.kategori=='kok', d.kategori=='yokluk_eki'],
                    ['hal_eden','olumsuzluk','kok','yokluk'], 'hal_yakin')
e=1e-4
ps0=np.where(d.surum=='v1',d.p_dogru,d.p_karsi); ps1=np.where(d.surum=='v1',d.p_karsi,d.p_dogru)
d['L']=np.log((ps0+e)/(ps1+e))
d['butce']=d.butce.fillna(0)
tam=d[d.yontem=='tam']
# K3: bağlam tam önbellekte doğru değilse çık
ok=tam[tam.cevap=='dogru'][['cift_id','surum','konum']]
d=d.merge(ok,on=['cift_id','surum','konum'])
w=d.pivot_table(index=['cift_id','grup','sablon_id','konum','yontem','butce'],columns='surum',values='L').dropna().reset_index()
w['ayrim']=w.v1-w.v2; w['egilim']=(w.v1+w.v2)/2
t=w[w.yontem=='tam'][['cift_id','konum','ayrim','egilim']].rename(columns={'ayrim':'ayrim_tam','egilim':'egilim_tam'})
w=w.merge(t,on=['cift_id','konum'])
n0=w[w.yontem=='tam'].groupby('grup').cift_id.nunique()
w=w[w.ayrim_tam>=4.4]
n1=w[w.yontem=='tam'].groupby('grup').cift_id.nunique()
print('K3 sonrası çift sayısı (en az bir konumda):'); print(pd.DataFrame({'önce':n0,'sonra':n1}))
w['kayip']=1-w.ayrim/w.ayrim_tam; w['d_egilim']=w.egilim-w.egilim_tam
w['bg']=np.where(w.butce>=5120,'ust',np.where(w.butce>=2048,'alt','tam'))
for yon in ['snapkv','expected','knorm']:
  for bg in ['ust','alt']:
    c=w[(w.yontem==yon)&(w.bg==bg)].groupby(['cift_id','grup'])[['kayip','d_egilim']].mean().reset_index()
    m=c.groupby('grup')[['kayip','d_egilim']].median().round(2)
    k=c[c.grup=='kok'].kayip
    s=[]
    for g in ['hal_eden','olumsuzluk']:
        x=c[c.grup==g].kayip
        s.append(f"{g}>kök p={mannwhitneyu(x,k,alternative='greater').pvalue:.3f}")
    o=c[c.grup=='olumsuzluk'].d_egilim; h=c[c.grup=='hal_eden'].d_egilim
    s.append(f"olm eğilim<0 p={wilcoxon(o,alternative='less').pvalue:.3f}")
    s.append(f"hal eğilim>0 p={wilcoxon(h,alternative='greater').pvalue:.3f}")
    print(f'\n== {yon} {bg}'); print(m.T.to_string()); print(' | '.join(s))
# cevap türleri
d['karar']=np.where(d[['p_dogru','p_karsi','p_yok']].max(axis=1)<0.5,'kararsiz',d.cevap)
for yon in ['snapkv','expected']:
    x=d[d.yontem==yon]
    print(f'\n{yon}: cevap oranları (üst bütçe 5120-7168)')
    print(pd.crosstab(x[x.butce>=5120].grup, x[x.butce>=5120].karar, normalize='index').round(3))
    kk=x[(x.karar=='karsi')]
    print('karşı üreten benzersiz çift/şablon:', kk.groupby('grup').agg(cift=('cift_id','nunique'),sablon=('sablon_id','nunique')).to_dict())
# StreamingLLM son konum
s=d[d.yontem=='streaming']; print('\nstreaming son konum doğru oranı:', (s.cevap=='dogru').mean().round(3))
# knorm kararsız
k=d[d.yontem=='knorm']; print('knorm kararsız oranı:', (k.karar=='kararsiz').mean().round(3))

print('\n=== Taban kontrolü: tam önbellekte ayrımı yüksek (>=15) çiftlerle')
for yon in ['snapkv','expected']:
    x=w[(w.yontem==yon)&(w.bg=='ust')&(w.ayrim_tam>=15)]
    c=x.groupby(['cift_id','grup'])[['kayip','d_egilim']].mean().reset_index()
    print(yon, c.groupby('grup').agg(n=('cift_id','size'),kayip=('kayip','median'),d_egilim=('d_egilim','median')).round(2).T.to_string())
    print('  hal>kök p=%.3f' % mannwhitneyu(c[c.grup=='hal_eden'].kayip,c[c.grup=='kok'].kayip,alternative='greater').pvalue)
