"""Matched prefill followed by 32 self-fed visual samples, with fixed gaze, motion and outcomes."""
import json
import time
import numpy as np
import torch
from saccade import model as M, data as D, train as T
from .panel import OUT,OLD,load_world
from .stream import RankOneStream, LegacyStream


@torch.no_grad()
def replay(m,cfg,c,obs,store_cls,seed):
    den=m.denoiser;dev=c['frames'].device
    b=len(c["frames"]); warm=64
    cache=den.new_cache()
    store=store_cls(den.place,b,dev)
    g=torch.Generator(device=dev)
    raw=[]
    with T.autocast(dev,cfg):
        rin,rs=m.record.scan(m.record.input(obs.p[:,:warm]),c['first'][:,:warm],m.record.zero(b,dev))
        fit=M.Percept(obs.p[:,:warm],obs.g[:,:warm],obs.v[:,:warm],obs.fix[:,:warm])
        emb=m.belief.percept_embed(fit,rs)
        seq=m.belief.tokens(emb,*(c[k][:,:warm] for k in ('reward','terminated','action')))
        y,carry=m.belief(seq,m.belief.initial(b,dev))
        pred=torch.cat([torch.zeros_like(y[:,:1]),y[:,1::2]],1)
        prior=m.belief.memory(pred)
        torch.cuda.synchronize(); t0=time.perf_counter()
        for t in range(warm):
            sl=slice(t,t+1); fix=obs.fix[:,sl]
            store.read(c['position'][:,sl],c['ts'][:,sl],c['episode'][:,sl],fix)
            cache=M.context_pass(den,tuple(z[:,sl] for z in obs.parts()),c['prev_action'][:,sl],(prior[:,sl],rin[:,sl]),fix,cache,cfg,g.manual_seed(seed+t),place=store)
        torch.cuda.synchronize(); t1=time.perf_counter()
        record=rs[:,-1]; pred=pred[:,-1:]
        fork=store.fork()
        for t in range(warm,warm+32):
            sl=slice(t,t+1);fix=obs.fix[:,sl];action=c['prev_action'][:,sl]
            fork.read(c['position'][:,sl],c['ts'][:,sl],c['episode'][:,sl],fix)
            old_record=record[:,None]
            memory=m.belief.memory(pred),old_record
            truth=tuple(z[:,sl] for z in obs.parts())
            parts=M.sample(den,[z.shape[2:] for z in truth],action,memory,fix,cache,cfg,g.manual_seed(seed+3512+t),place=fork)
            cache=M.context_pass(den,parts,action,memory,fix,cache,cfg,g.manual_seed(seed+t),place=fork)
            _,after=m.record.scan(m.record.input(parts[0]),c['first'][:,sl],record)
            q=m.belief.percept_embed(M.Percept(*parts,fix),after)
            token=m.belief.tokens(q,*(c[k][:,sl] for k in ('reward','terminated','action')))
            forecast=m.outcome.reward_logp(m.outcome.features(pred,None),c['reward'][:,sl])[:,0]
            pred,carry=m.belief(token,carry,backend='contiguous');pred=pred[:,1:2]
            record=after[:,0]
            err=(parts[0].float()-truth[0].float()).square().mean((1,2,3))
            raw.append((parts[0].float().clone(),err,forecast))
        torch.cuda.synchronize(); t2=time.perf_counter()
    return [torch.stack(col,1).cpu().numpy() for col in zip(*raw)],[(t1-t0)/warm,(t2-t1)/32]


def main():
    torch.set_num_threads(2);cfg,m=load_world()
    eps=[e for e in D.load_split(cfg)["dev"] if e.T>=256]
    eps=[eps[i] for i in np.random.default_rng(23912).choice(len(eps),48,replace=False)]
    looks=np.load(OLD/"initial/acquired100_looks.npy")
    arm={k:[] for k in ('native','new')}
    result={k:[] for k in arm}
    n=4
    for start in range(0,24,n):
        src=[[(i+start,i+1,t,*looks[i+start,t]) for t in range(96)] for i in range(n)]
        c=T.tensors(D.gather(eps,src,sensor=cfg['memory']['sensor']),torch.device('cuda'))
        with torch.no_grad(),T.autocast(torch.device('cuda'),cfg):
            obs=m.perception(c['frames'],c['fixation'])
        for k,cls in list((('native',LegacyStream),('new',RankOneStream)))[::1 if start//n%2==0 else -1]:
            data,sec=replay(m,cfg,c,obs,cls,72013+start*102)
            result[k].append(data);arm[k].append(sec)
        print(start+n,flush=True)
    x,y=([np.concatenate(col) for col in zip(*result[k])] for k in ('native','new'))
    idx=np.random.default_rng(44381).integers(24,size=(5000,24))
    rows={}
    for begin,end in ((0,1),(0,8),(8,16),(16,32),(0,32)):
        t=slice(begin,end)
        a=x[1][:,t].mean(1);b=y[1][:,t].mean(1)
        d=(y[2][:,t]-x[2][:,t]).mean(1)
        slopes=100*(b[idx].sum(1)/a[idx].sum(1)-1)
        rows[f'{begin+1}-{end}']=dict(native_mse=float(a.mean()),alternative_mse=float(b.mean()),
                     rel_percent=float(100*(b.mean()/a.mean()-1)),ci=np.quantile(slopes,[.025,.975]).tolist(),
                     paired_latent_rms=float(np.mean((x[0][:,t]-y[0][:,t])**2)**.5),
                     reward_logp=float(d.mean()),reward_ci=np.quantile(d[idx].mean(1),[.025,.975]).tolist())
    (OUT/'dream.json').write_text(json.dumps(dict(episodes=[e.key for e in eps[:24]],timing=arm,quality=rows),indent=2)+'\n')
    print(rows,flush=True)
if __name__=='__main__':main()
