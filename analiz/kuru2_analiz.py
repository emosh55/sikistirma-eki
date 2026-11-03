# Kuru koşu 2 keşif analizi: soru önce vs soru sonra (geliştirme, orta). Çalıştır: python analiz/kuru2_analiz.py (repo kökünden)
import pandas as pd, numpy as np
from scipy.stats import wilcoxon, mannwhitneyu
e=1e-4
def hazirla(f, extra=None):
    d=pd.read_csv(f, low_memory=False); d=d[d.yontem!='ignesiz'].copy()
    if extra is not None: d=d[extra(d)]
    d['grup']=np.select([d.ek_turu=='e/den', d.kategori=='olumsuzluk', d.kategori=='kok', d.kategori=='yokluk_eki'],['hal_eden','olumsuzluk','kok','yokluk'],'hal_yakin')
    ps0=np.where(d.surum=='v1',d.p_dogru,d.p_karsi); ps1=np.where(d.surum=='v1',d.p_karsi,d.p_dogru)
    d['L']=np.log((ps0+e)/(ps1+e)); d['butce']=d.butce.fillna(0)
    return d
def genis(d):
    ok=d[(d.yontem=='tam')&(d.cevap=='dogru')][['cift_id','surum','konum']]
    d=d.merge(ok,on=['cift_id','surum','konum'])
    w=d.pivot_table(index=['cift_id','grup','konum','yontem','butce'],columns='surum',values='L').dropna().reset_index()
    w['ayrim']=w.v1-w.v2; w['egilim']=(w.v1+w.v2)/2
    t=w[w.yontem=='tam'][['cift_id','konum','ayrim','egilim']].rename(columns={'ayrim':'ayrim_tam','egilim':'egilim_tam'})
    w=w.merge(t,on=['cift_id','konum']); w=w[w.ayrim_tam>=4.4]
    w['kayip']=1-w.ayrim/w.ayrim_tam; w['d_egilim']=w.egilim-w.egilim_tam
    return w
so=hazirla('sonuclar/kuru_soru_once.csv')
sa=hazirla('sonuclar/kuru_kosu.csv', lambda d:(d.bolum=='gelistirme')&(d.konum=='orta'))
print('soru_once rows',len(so),'cift',so.cift_id.nunique(),'| sonra (kuru_kosu dev orta) cift',sa.cift_id.nunique())
print('tam cevap dogru oranı: once',(so[so.yontem=='tam'].cevap=='dogru').mean().round(3),' sonra',(sa[sa.yontem=='tam'].cevap=='dogru').mean().round(3))
wo=genis(so); ws=genis(sa)
print('K3 sonrası çift: once',wo[wo.yontem=='tam'].groupby('grup').size().to_dict(),' sonra',ws[ws.yontem=='tam'].groupby('grup').size().to_dict())
for yon in ['snapkv','expected','knorm']:
  for b in [4096,2048,512]:
    a=wo[(wo.yontem==yon)&(wo.butce==b)].set_index(['cift_id','grup'])[['kayip','d_egilim']]
    c=ws[(ws.yontem==yon)&(ws.butce==b)].set_index(['cift_id','grup'])[['kayip','d_egilim']]
    m=a.join(c,lsuffix='_once',rsuffix='_sonra',how='inner').reset_index()
    if len(m)==0: print(yon,b,'eşleşme yok'); continue
    g=m.groupby('grup')[['kayip_once','kayip_sonra']].median().round(2)
    p=wilcoxon(m.kayip_once,m.kayip_sonra).pvalue
    print(f'\n{yon} {b}: n={len(m)} once med {m.kayip_once.median():.2f} sonra {m.kayip_sonra.median():.2f} p={p:.2g}')
    print(g.T.to_string())
# cevap oranları
for nm,d in [('once',so),('sonra',sa)]:
    x=d[d.yontem.isin(['snapkv','expected','knorm'])&d.butce.isin([4096,2048,512])]
    print('\n',nm); print(pd.crosstab([x.yontem,x.butce],x.cevap,normalize='index').round(3))
# grup karşılaştırması soru-önce içinde
print('\nsoru önce: hal_eden vs kök kayıp')
for yon in ['snapkv','expected']:
  for b in [4096,2048]:
    c=wo[(wo.yontem==yon)&(wo.butce==b)]
    h=c[c.grup=='hal_eden'].kayip; k=c[c.grup=='kok'].kayip
    print(yon,b,'hal',round(h.median(),2),len(h),'kök',round(k.median(),2),len(k),'p=%.3f'%mannwhitneyu(h,k,alternative='greater').pvalue)
# Serbest cevap uyumu: açgözlü üretilen harf = ilk sıradaki en olası harf mi
import json
d=pd.read_csv('sonuclar/kuru_serbest.csv',low_memory=False)
lab=d.p_siralar.apply(lambda s:int(np.argmax(json.loads(s)[0])))
v1=d.surum=='v1'
harf=np.where(lab==2,'C',np.where((lab==0)==v1,'A','B'))
s=d.serbest.astype(str).str.strip().str[:1]
print('\nserbest == ilk sıra argmax:',(s==harf).mean().round(4),'n=',len(d))
sl=np.where(s=='C','yok',np.where((s=='A')==v1,'dogru','karsi'))
print('tek sıra cevabı vs 6 sıra ortalaması uyumu:',(sl==d.cevap).mean().round(3))
print(pd.crosstab(d.cevap,sl))
