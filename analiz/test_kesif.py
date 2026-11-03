# Test sonrası KEŞİF (ön kayıtlı değil): kuru koşu ile test arasında parti ve konum kırılımı. python analiz/test_kesif.py
import pandas as pd, numpy as np, json
from scipy.stats import mannwhitneyu
E=1e-4
sab={json.loads(l)['sablon_id']:json.loads(l).get('parti',1) for l in open('veri/sablon_taslak.jsonl')}
def w_yap(f):
    d=pd.read_csv(f,low_memory=False); d=d[d.yontem!='ignesiz']
    d['grup']=np.select([d.ek_turu=='e/den',d.kategori=='olumsuzluk',d.kategori=='kok',d.kategori=='yokluk_eki'],['hal','olumsuzluk','kok','yokluk'],'hal_yakin')
    ps0=np.where(d.surum=='v1',d.p_dogru,d.p_karsi); ps1=np.where(d.surum=='v1',d.p_karsi,d.p_dogru)
    d['L']=np.log((ps0+E)/(ps1+E)); d['butce']=d.butce.fillna(0)
    ok=d[(d.yontem=='tam')&(d.cevap=='dogru')][['cift_id','surum','konum']]; d=d.merge(ok,on=['cift_id','surum','konum'])
    w=d.pivot_table(index=['cift_id','grup','sablon_id','konum','yontem','butce'],columns='surum',values='L').dropna().reset_index()
    w['ayrim']=w.v1-w.v2
    t=w[w.yontem=='tam'][['cift_id','konum','ayrim']].rename(columns={'ayrim':'ayrim_tam'})
    w=w.merge(t,on=['cift_id','konum']); w=w[w.ayrim_tam>=4.4]; w['kayip']=1-w.ayrim/w.ayrim_tam
    w['parti']=w.sablon_id.map(sab); return w
for f in ['sonuclar/kuru_kosu.csv','sonuclar/test.csv']:
    w=w_yap(f); print('=====',f)
    tm=w[w.yontem=='tam'].groupby(['cift_id','grup']).ayrim_tam.mean().reset_index()
    print('tam ayrım medyanı:',tm.groupby('grup').ayrim_tam.median().round(1).to_dict())
    for y in ['snapkv','expected']:
        c=w[(w.yontem==y)&(w.butce>=5120)].groupby(['cift_id','grup','parti'])['kayip'].mean().reset_index()
        print(y,'parti x grup kayıp medyan:',c.groupby(['grup','parti']).kayip.agg(['median','size']).round(2).loc[['hal','kok']].to_dict('index'))
        k=w[(w.yontem==y)&(w.butce>=5120)].groupby(['konum','grup']).kayip.median().unstack().round(2)[['hal','kok']]
        print(' konum:',k.to_dict('index'))
