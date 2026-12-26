"""Checkpoint two. Recompute outcomes from native telemetry and align to the corrected lessons."""
from pathlib import Path
import sys, json, numpy as np
D = Path(__file__).resolve().parent
B = D.parent/'20261226_memory_review'
sys.path.insert(0,str(B))
from paired import load, ci, bootstrap, estimate
def save(name,d):
    (D/(name+'.json')).write_text(json.dumps(d,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')

def logs():
    out={}
    for who in ['ap15','ap1_maze','asking_craftax','asking_maze']:
        p=D.parents[1]/('saccade_'+who)/'p1_world1'/'log.jsonl'
        a={}
        rows=[r for r in map(json.loads,p.read_text().splitlines()) if 'asking' not in who or r['update']<=5000]
        for lo,hi in [(0,2500),(2500,5000),(0,5000),(5000,12500),(12500,15625),(0,15625)]:
            if rows[-1]['update'] < hi:continue
            if 'asking' in who and hi>5000: continue
            h=[r for r in rows if 'steps' in r and lo<r['update']<=hi]
            x=np.array([r['sec_per_update']*64/r['steps'] for r in h])
            ts=np.diff([lo]+[r['update'] for r in h])
            good=np.array([r['update']>1 and (r['update']-25)%2500 or False for r in h])>0
            ii=hi-lo
            assert ts.sum()==ii
            z=a[f'{lo}-{hi}']=dict(n=len(h),steady=len(x[good]),ordinary_mean=x[good].mean(),p10_p50_p90=np.percentile(x[good],[10,50,90]),peak_gib=max(r['peak_gib'] for r in h),hours=sum(np.array([r['sec_per_update'] for r in h])*ts)/3600,eye_release=sum(r.get('eye_release_seconds',0) for r in rows if lo<r['update']<=hi)/3600)
            if lo==0 and hi==5000:print(who,'first fifth',z)
        out[who]=a
    save('history',out)

def metadata(world,x):
    meta=dict(np.load(B/f'{world}_metadata.npz'))
    w,t=x[:,:2].T.astype(int)
    if world=='maze':
        paid=meta['y_ever'][w,t]>0
        strict=meta['known'][w,t] & (meta['age'][w,t]>=65)
        old=x[:,2]==0
        assert np.array_equal(x[:,3],meta['teacher'][w,t]) or len(np.unique(w))==48
        y=np.load(B/'maze_advice.npz')
        a,b,c,e,f,h,j=y['y'][np.searchsorted(y['ids'],w),t].T
        assert np.all(e==x[:,3])
        return dict(old=old,recent=x[:,2]==1,paid=old&paid,unpaid=old&~paid,strict_paid=old&paid&strict,strict_unpaid=old&strict&~paid,
                    paid_any=(e<6)&paid&strict,unpaid_any=(e<6)&~paid&strict,wall_only=old&(e!=h)&(e==f),thing_only=old&(e==h)&(e!=f))
    reverse=np.full((144,meta['clock'].max()+2),-1)
    reverse[np.arange(144)[:,None],meta['clock']]=np.arange(2520)
    j=reverse[w,t].astype(int)
    on=(j>=0)& ~meta['sleep'][w,j]
    turn=np.isin(x[:,3],np.arange(1,5))&(meta['prev'][w,j]!=x[:,3])&np.isin(meta['prev'][w,j],np.arange(1,5))
    return dict(old=on&(x[:,2]==0),recent=on&(x[:,2]==1),turn=on&(x[:,2]==0)&turn)

def actions(x,names,panels):
    w,t,need,best=x[:,:4].T.astype(int)
    loss=-x[:,4:4+len(names)].astype(float)
    cmd=x[:,4+len(names):].astype(int)
    assert cmd.shape==loss.shape
    isright=(cmd==best[:,None]).astype(float)
    out={}
    for group,ok in panels.items():
        if not ok.sum():continue
        data=np.stack([isright,isright[:,:1]-isright,loss,loss-loss[:,:1],cmd!=cmd[:,:1]],-1)
        res=np.array(estimate(data[ok].reshape(ok.sum(),-1).T,w[ok])).reshape(len(names),5,3)
        out[group]=dict(cases=ok.sum(),worlds=np.unique(w[ok]).size,conds={n:dict(zip(['accuracy','loss_pts','nll','extra_nats','changed'],v)) for n,v in zip(names,res)})
    return out

def examine(world):
    out={}
    d=load(world,2,'how-motor')
    x=d['rows']
    out['motor']=actions(x,d['names'],metadata(world,x))
    for grp,data in out['motor'].items():
        print(world,grp,data['cases'],data['worlds'],*(n+' '+str([round(float(v[0]),5) for k,v in data['conds'][n].items() if k in ('loss_pts','extra_nats','changed')]) for n in ['without round 3','chain cut']))
    d=load(world,2,'how-denoiser')
    x=d['rows']; out['den']={}
    for group,k in zip(['visible','hidden','past_life','revised','other_angle','unseen'],range(6)):
        a=x[x[:,2]==k,3:].astype(float)
        if not len(a):continue
        w=x[x[:,2]==k,0].astype(int);i=np.unique(w,return_inverse=True)[1]
        s=bootstrap(len(np.unique(w))) @ np.stack([np.bincount(i,z) for z in a.T],axis=1)
        out['den'][group]=dict(worlds=len(np.unique(w)),cases=len(w),ratio={n:ci(z/s[:,0]) for n,z in zip(d['names'],s.T)})
    d=load(world,2,'how-mamba')
    x=d['rows']; w=x[:,0].astype(int); t=x[:,1].astype(int)
    panels=dict(late=t>=(1265 if world=='craftax' else 500))
    if world=='craftax':
        meta=dict(np.load(B/'craftax_metadata.npz'))
        np.testing.assert_array_equal(x[:,2],meta['reward'][w,(np.arange(len(w))%2520)])
        c=np.arange(len(w))%2520
        z=np.load(B/'waking.npz')
        panels.update(repeat=z['woke'][w,c] & z['had'][w,c],first=z['first'][w,c],sleep=meta['sleep'][w,c],awake=~meta['sleep'][w,c])
    else:
        panels['paid']=x[:,2]>0
    out['mamba']={k:dict(zip(d['names'],estimate((x[u,3:4]-x[u,3:]).T,w[u]))) for k,u in panels.items() if u.sum()}
    save('ablate_'+world,out)
if __name__=='__main__':
    logs()
    for w in ['maze','craftax']:examine(w)
