import sys,json,numpy as np
sys.path[:0]=['ron_direct4000_20261223']
from ron_evaluate import apply
S=(2026121301,2026121302,2026121303); sel=json.load(open('state_danger_20261224/selection.json'))['platt']
for name,R in (('人間','state_danger_20261224'),('PMC','ai_selfplay_20261224/work/pmc200_full/danger')):
    d=f'{R}/cache/final/'; x=np.load(d+'x.npy'); y=np.minimum(np.load(d+'shanten.npy'),3); T=np.load(d+'timing.npy'); t=T.sum((2,3)); hc=T[...,0::2].sum((2,3))/np.maximum(t,1)
    ri=x[:,[208,279,350]]>0; m=x[:,[207,278,349]]; p=np.mean([np.exp(np.load(f'{R}/scores/state_新_{s}.npy'))[...,0] for s in S],0); u=~ri
    print('==',name,'手出し率',round(float(hc[u&(t>0)].mean()),3),'巡目平均',round(float(t[u].mean()),1))
    for lab,g in [(f'鳴き{k}',m==k) for k in range(4)]+[('鳴き4',m>=4)]+[('序盤',t<=6),('中盤',(t>6)&(t<=12)),('終盤',t>12)]:
        q=u&g
        if q.sum(): print(lab,'割合%.3f'%(q.sum()/u.sum()),'n',q.sum(),'実際テンパイ%.3f'%(y[q]==0).mean(),'予測平均%.3f'%p[q].mean(),'50%%以上%.3f'%(p[q]>=.5).mean(), '三向聴以上%.3f'%(y[q]==3).mean())
    c=np.load(d+'candidates.npy')>0; un=np.load(d+'union.npy'); P=np.mean([apply(sel[str(s)],(1-np.prod(1-np.load(f'{R}/scores/danger_新_{s}.npy'),1))) for s in S],0)
    for a,b in ((0,.01),(.01,.05),(.05,.1),(.1,.2),(.2,1.01)):
        q=c&(P>=a)&(P<b); print(f'危険 {a}-{b}',q.sum(),'予測%.3f 実際%.4f'%(P[q].mean(),un[q].mean()))
    tp=(y==0)&u; any_=((y==0)|ri).any(1); q=c&(P>=.1); print('誰かテンパイの局面',round(any_.mean(),3),'その局面だけの10%%以上: 的中%.3f 発見%.3f'%(un[q&any_[:,None]].mean(),un[q].sum()/un[c].sum()))
    print('テンパイの相手(リーチ以外)',tp.sum(),'鳴きありの割合%.3f'%(m[tp]>0).mean())
