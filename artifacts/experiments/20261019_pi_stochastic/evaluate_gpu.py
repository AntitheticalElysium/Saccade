"""Paired H1 samples at real histories; root fans score the same current conditional."""
from model import *
import argparse,time,gc
import direct_model as DM
import transport_model as TM
import direct_coherence as C
import scroll

def decode(x,bank,real):
    z=C.decode(x,bank,real);return dict(hud=C._linear(bank['heads']['hud'],x[...,63:,:].flatten(-2),True),tile=z['tile'],mob={k:v[...,:3] for k,v in z['mob'].items()})

@torch.no_grad()
def run():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=(1,2));a=p.parse_args();seed=a.seed;settings()
    panel=load(BASE/'panel.pt');R=200;M=8;bank=load(BASE/'snap_bank_readers.pt');rp=BASE/'learned_innovation/eval_u3000_h01/mob_heads.pt';real=load(rp)['heads']['real']
    paths={arm:OUT/f'training/s{seed}_{arm}/head_u10000.pt' for arm in ('mean','edm')};nets={arm:Head(seed).cuda().eval() for arm in paths};states={arm:load(p) for arm,p in paths.items()}
    for arm,n in nets.items():n.load_state_dict(states[arm]['head'])
    assert states['mean']['scale']==states['edm']['scale'];scale=states['mean']['scale'];w=world(seed);before=digest(w);headbefore={arm:digest(n) for arm,n in nets.items()}
    src=pins([*identities(),Path(__file__),PARENTS[seed],*paths.values(),BASE/'panel.pt',BASE/'snap_bank_readers.pt',rp,Path(C.__file__),Path(scroll.__file__)])
    dest=OUT/f'evaluation_s{seed}.pt'
    if dest.exists():assert load(dest)['source_sha256']==src;return
    result={q:dict(hud=torch.empty(R,M,16,16),tile=torch.empty(R,M,16,63,dtype=torch.long),mob={r:torch.empty(R,M,16,63,3,dtype=torch.bool) for r in ('bank','real')},shift=torch.empty(R,M,16,dtype=torch.long)) for q in ('native','mean','edm','copy','successor')}
    ng=torch.Generator().manual_seed(2026102020);native_rng=torch.Generator().manual_seed(2026101950);begin=time.time()
    for i in range(0,R,8):
        n=min(8,R-i)
        for k in range(16):
            ctx=panel['tokens'][i:i+n,k+1:k+16].float().cuda();fr=torch.cat([ctx,torch.zeros_like(ctx[:,:1])],1);ac=F.pad(panel['actions'][i:i+n,k+1:k+16].cuda(),(0,1));b,h=w.backbone_full(fr,ac)
            after=F.layer_norm(w.reference(fr,ac,b,h)[:,-2].float(),(192,)).half().float()
            # Train features use the same common FP16 interface after fresh FP32 backbone extraction.
            cond=(ctx[:,-1],after,b[:,-2].half().float(),h[:,-2].half().float(),ac[:,-2])
            mean_res=mean(nets['mean'],cond);mstate=F.layer_norm(after+scale*mean_res,(192,)).half().cpu().float()[:,None].expand(-1,M,-1,-1)
            condm=tuple(x.repeat_interleave(M,0) for x in cond);noise=torch.randn(n*M,81,192,generator=ng).cuda();res=sample(nets['edm'],condm,noise)
            estate=F.layer_norm(condm[1]+scale*res,(192,)).half().cpu().float().reshape(n,M,81,192)
            # Native completion is frame-separable, with matched same root condition/noiseless afterstate semantics.
            frm=fr[:,-2:-1].repeat_interleave(M,0);am=ac[:,-2:-1].repeat_interleave(M,0);bm=b[:,-2:-1].repeat_interleave(M,0);hm=h[:,-2:-1].repeat_interleave(M,0)
            nn=DM.draw_noise((n*M,1),native_rng)[0].cuda();gum=TM.draw_gumbel((n*M,1),native_rng)[0].cuda();native=w.complete(frm,am,bm,hm,nn,gum)[0][:,0].half().cpu().float().reshape(n,M,81,192)
            values=dict(native=native,mean=mstate,edm=estate,copy=ctx[:,-1].half().cpu().float()[:,None].expand(-1,M,-1,-1),successor=panel['tokens'][i:i+n,k+16].float()[:,None].expand(-1,M,-1,-1))
            prev=ctx[:,-1].half().cpu().float()[:,None].expand(-1,M,-1,-1)
            for q,x in values.items():
                z=decode(x,bank,real)
                for key in ('hud','tile'):result[q][key][i:i+n,:,k]=z[key]
                for reader in ('bank','real'):result[q]['mob'][reader][i:i+n,:,k]=z['mob'][reader]
                result[q]['shift'][i:i+n,:,k]=scroll.estimate(prev,x)
        if i==0 or (i+n)%40==0:print(json.dumps(dict(stage='generation_H1',seed=seed,done=i+n,total=R,seconds=time.time()-begin)),flush=True)
    assert digest(w)==before and all(digest(nets[arm])==headbefore[arm] for arm in nets)
    save(dest,dict(complete=True,seed=seed,M=M,results=result,world_digest_before=before,world_digest_after=digest(w),head_digests=headbefore,
        solver_steps=32,solver_evaluations=63,precision='FP32 net / FP64 solver; frozen features common FP16 interface',source_sha256=src,seconds=time.time()-begin))
    print(json.dumps(dict(stage='generation_H1_complete',seed=seed,seconds=time.time()-begin)),flush=True)
if __name__=='__main__':run()
