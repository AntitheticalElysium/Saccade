"""Does a high correspondence score imply the recalled occurrence is physically correct?"""
import inspect,json,textwrap
import numpy as np
import torch
from scipy.stats import rankdata
from saccade import model as M,train as T,data as D
from .panels import raw_labels,facts,OFF
from .train_arm import OUT,HIST,load

@torch.no_grad()
def main():
    torch.set_num_threads(2);cfg=T.load_cfg();m=M.M0(cfg);m.load_state_dict(load(HIST/'native/weights.pt')['model'])
    mem=m.denoiser.place
    source=inspect.getsource(M.PlaceMemory.route)
    key='return supported, Aligned(rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], group, bounds, key[:, 1],\n                                  loc.phase(rows[at, 5:7]))'
    assert source.count(key)==1
    source=source.replace(key,key.replace('return supported, Aligned','aligned = Aligned')+'\n        return supported, (aligned,rows[:,4])')
    names=dict(vars(M));exec(textwrap.dedent(source),names)
    items=json.load(open(OUT/'panels.json'))['panels']['replicate']['items'];games={e.key:e for e in D.load_split(cfg)['monitor']}
    absolute,terrain,offset=raw_labels('monitor');collected={}
    import hashlib
    for item in items:
        e=games[item['key']];N=item['length'];i=offset[e.shard,e.slot];true=absolute[i:i+N].astype(int);truth=true-true[0]
        archive=facts(true,terrain[i:i+N])['archive']
        times=np.arange(N-249,N,16)
        seed=int(hashlib.sha256(e.key.encode()).hexdigest()[:8],16);uniform=np.random.default_rng(seed).random(N)
        for mode in ('clean','origin','two','ten'):
            p=truth.copy()
            if mode=='origin':p+=np.array([2,-3])
            if mode in ('two','ten'):
                delta=np.diff(p,axis=0,prepend=p[:1]);delta[uniform<(.02 if mode=='two' else .10)]=0;p=delta.cumsum(0)
            pos=torch.from_numpy(p);ts=torch.from_numpy(times)[None];uid=torch.ones_like(ts)
            allseen=torch.cat((torch.ones(N,1,dtype=torch.long),torch.arange(N)[:,None],pos),1)[None]
            sup,read=names['route'](mem,allseen,uid,ts,pos[times][None],torch.ones_like(uid,dtype=torch.bool))
            if read is None:continue
            a,donor_t=read
            t=times[a.time.numpy()];src=a.src.numpy();dst=a.dst.numpy();old=donor_t.numpy()
            mask=(dst<63)&(src<63);mask[mask]&=archive[t[mask],dst[mask]]
            t=t[mask];src=src[mask];dst=dst[mask];old=old[mask]
            phi=mem.location
            err=(phi.phase(pos[t])+phi.psi[dst])-(phi.phase(pos[old])+phi.psi[src])
            similarities=err.cos().mean(-1).numpy()
            good=((true[t]+OFF[dst])==(true[old]+OFF[src])).all(-1)
            consistency=[]
            for j,s,k,h in zip(t,src,dst,old):
                hits=(p[:j-mem.window]==p[h]).all(-1)
                correct=((true[:j-mem.window]+OFF[s])==(true[j]+OFF[k])).all(-1)
                consistency.append(correct[hits].mean())
            collected.setdefault(mode,[]).append(dict(ep=e.key,total=int(archive[times].sum()),n=len(t),right=good.tolist(),
                                                       score=similarities.tolist(),consistency=consistency,pose_l1=np.abs(p[times]-truth[times]-(p[0]-truth[0])).sum(1).tolist()))
    report={}
    for mode,batch in collected.items():
        good=np.concatenate([x['right'] for x in batch]).astype(bool);sim=np.concatenate([x['score'] for x in batch])
        report[mode]=dict(routed=len(good),eligible=sum(x['total'] for x in batch),first_correct=float(good.mean()),
                          fraction_consistent=float(np.mean(np.concatenate([x['consistency'] for x in batch]))),
                          median_drift=float(np.median(np.concatenate([x['pose_l1'] for x in batch]))),
                          median_score_right=float(np.median(sim[good])) if good.any() else None,
                          median_score_wrong=float(np.median(sim[~good])) if (~good).any() else None,
                          auc=float((rankdata(sim)[good].sum()-good.sum()*(good.sum()+1)/2)
                                    /(good.sum()*(~good).sum())) if good.any() and (~good).any() else None)
    (OUT/'address_stress.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':main()
