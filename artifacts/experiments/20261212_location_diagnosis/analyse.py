"""Paired episode statistics for the diagnostic interventions."""
from pathlib import Path
import json
import numpy as np
from .crossed import OUT,PARENT

def costs(path,arm='intact',mask='archive'):
    with np.load(path) as z:
        ix=z['regular'];eps=z['episode'][ix];v=.1*z[f'{arm}0_rgb_{mask}'][ix]+.55*z[f'{arm}4_rgb_{mask}'][ix]
        return np.bincount(eps,weights=v),np.bincount(eps,weights=.65*z['n_'+mask][ix])

def compare(x,y):
    x=np.asarray(x);y=np.asarray(y)
    rng=np.random.default_rng(75388);ix=rng.integers(len(x),size=(5000,len(x)))
    a=x[ix].sum(1);b=y[ix].sum(1);bs=100*(a[b>0]/b[b>0]-1)
    return dict(pct=float(100*(x.sum()/y.sum()-1)),ci=np.quantile(bs,[.025,.975]).tolist())

def records():
    vals={};agg={};parity={}
    for f in sorted(OUT.glob('verified-*/eval/*.npz')):
        m,w,s,r,k=f.parents[1].name.removeprefix('verified-').split('-')
        v,n=costs(f);b,_=costs(f,'empty')
        vals[m,w,int(s),r+k]=v
        agg[f.parents[1].name]={'mse':v.sum()/n.sum(),'intact_vs_empty':compare(v,b)}
        if m==w and r==k:
            old=PARENT/'eval'/f"{m}_{s}_replicate{'_drift' if r=='1' else ''}.npz"
            base,_=costs(old)
            parity[f.parents[1].name]=compare(v,base)
    pairs={}
    for s in (73034,94673):
        for w in ('ridge','mub_min'):
            for m in ('ridge','mub_min'):
                for a,b in [('00','11'),('01','11'),('10','11'),('01','00'),('10','00')]:
                    if (m,w,s,a) in vals and (m,w,s,b) in vals:
                        pairs[f'{m} on {w} {s} geometry {a} vs {b}']=compare(vals[m,w,s,a],vals[m,w,s,b])
            for h in ('00','11'):
                if ('mub_min',w,s,h) in vals and ('ridge',w,s,h) in vals:
                    pairs[f'MUB vs ridge on {w} {s} {h}']=compare(vals['mub_min',w,s,h],vals['ridge',w,s,h])
    return dict(raw=agg,paired=pairs,original_endpoint=parity)

def camera(rows):
    d=np.array([[0,0],[-1,0],[0,-1],[0,1],[1,0]])
    eps=sorted({x['ep'] for x in rows});res={}
    for kind in ('real','supplied','held_pose'):
        for subset in ('all','first','late'):
            selected=[x for x in rows if x['kind']==kind and (subset=='all' or (x['h']==1 if subset=='first' else x['h']>=17))]
            if not selected:continue
            truth=np.array([x['delta'] for x in selected]);moved=(truth!=0).any(1);key=np.array([x['action'] for x in selected]);movecmd=np.isin(key,[1,2,3,4])
            scores=[np.array([x[k] for x in selected]) for k in ['token','terrain']];best=[a.argmin(1) for a in scores]
            ratio=[(r[:,0]/np.maximum(r[:,1],1e-15)) for r in [np.sort(a,axis=1) for a in scores]];mask=(best[0]==best[1])&(ratio[0]<=.8)&(ratio[1]<=.8)
            names={ 'token': (best[0],np.ones(len(truth),bool)), 'terrain':(best[1],np.ones(len(truth),bool)), 'both_confident': (best[0],mask)}
            if kind=='real':names['raw_pixels']=(np.array([x['pixel'] for x in selected]).argmin(1),np.ones(len(truth),bool))
            for what,(bi,keep) in names.items():
                right=(d[bi]==truth).all(1)
                def rate(k):
                    ix=keep&k
                    return [int(np.sum(ix&right)),int(ix.sum())]
                res[kind+'_'+subset+'_'+what]=dict(total=len(keep),kept=int(keep.sum()),correct=rate(np.ones(len(keep),bool)),moved=rate(moved),stayed=rate(~moved),blocked=rate(~moved&movecmd),on_move_inferred_stay=int((keep&moved&(bi==0)).sum()))
    return res

def strength():
    out={}
    for f in sorted(OUT.glob('dose-*/eval/*.npz')):
        result={}
        for mask in ('archive','donor_right','donor_wrong','wrong_same','wrong_different'):
            y,n=costs(f,mask=mask)
            if not n.sum():continue
            levels={}
            for a in ('empty','quarter','half','intact'):
                v,_=costs(f,arm=a,mask=mask);levels[a]=dict(mse=v.sum()/n.sum(),vs_intact=compare(v,y))
            with np.load(f) as z:energy=z['read_energy_'+mask][z['regular']].sum()/(n.sum()/.65)
            result[mask]=dict(cells=int(np.rint(n.sum()/.65)),injected_energy=float(energy),doses=levels)
        out[f.parents[1].name]=result
    return out

def repair():
    result={}
    for f in sorted(OUT.glob('repair-*/eval/*.npz')):
        mode,seed,policy=f.parents[1].name.split('-')[1:]
        x,n=costs(f);abl={}
        for h in ('00','11'):
            baseline=OUT/f'verified-{mode}-{mode}-{seed}-{h[0]}-{h[1]}'/'eval'/f'{mode}_{seed}_replicate_drift.npz'
            if baseline.exists():abl[h]=compare(x,costs(baseline)[0])
        result[f.parents[1].name]=dict(mse=x.sum()/n.sum(),vs_geometry=abl)
    return result


def receipts():
    data={}
    for f in sorted(OUT.glob('*/eval/*.npz')):
        name=f.parents[1].name
        if not name.startswith(('verified-','dose-','native-','repair-')):continue
        for mask in (('archive','donor_right','donor_wrong','wrong_same','wrong_different') if name.startswith('dose-') else ('archive',)):
            for arm in (('empty','quarter','half','intact') if name.startswith('dose-') else ('empty','intact')):
                x,n=costs(f,arm,mask)
                data[f'{name}_{mask}_{arm}']=x
            data[f'{name}_{mask}_count']=n/.65
    np.savez_compressed(OUT/'episode_costs.npz',**data)


def repeat():
    result={}
    for f in sorted(OUT.glob('native-*/eval/*.npz')):
        mode,seed,drift=f.parents[1].name.split('-')[1:]
        x,_=costs(f);v=OUT/f'verified-{mode}-{mode}-{seed}-{drift}-{drift}'/'eval'/f'{mode}_{seed}_replicate_drift.npz'
        y,_=costs(v)
        with np.load(f) as a,np.load(v) as b:
            different=[k for k in a.files if not np.array_equal(a[k],b[k])]
        result[mode]=dict(checked_fields=len(a.files),differing_fields=different,archived_ratio=compare(x,y))
    return result


if __name__=='__main__':
    out=records();out['strength']=strength();out['repair']=repair();out['native_repeat']=repeat()
    for f in OUT.glob('dream_camera_*.json'):out[f.stem]=camera(json.loads(f.read_text()))
    (OUT/'paired.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    receipts()
