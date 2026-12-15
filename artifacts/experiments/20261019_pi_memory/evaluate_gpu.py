"""Frozen native teacher and recursive evaluation, FP32 shared inputs/noise/readers."""
from context_world import *
import argparse,time,gc
import direct_model as DM
import transport_model as TM
import direct_coherence as C
import scroll

def dec(x,bank,head):
    z=C.decode(x,bank,head)
    return dict(hud=C._linear(bank['heads']['hud'],x[...,63:,:].flatten(-2),True),tile=z['tile'],mob={k:v[...,:3] for k,v in z['mob'].items()})

@torch.no_grad()
def run():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=(1,2));p.add_argument('--arm',choices=('parent','short15','long63'),required=True)
    p.add_argument('--update',type=int,default=3000);a=p.parse_args();config=settings()
    path=PARENTS[a.seed] if a.arm=='parent' else OUT/f'training/s{a.seed}_{a.arm}/pi_u{a.update:04d}.pt'
    enc=load(OUT/'evaluation/tokens.pt');assert enc['complete'];tok=enc['tokens'];truth=load(OUT/'evaluation/frames_truth.pt');acts=truth['actions'];R=len(tok);M=8
    bank=load(BASE/'snap_bank_readers.pt');rp=BASE/'learned_innovation/eval_u3000_h01/mob_heads.pt';head=load(rp)['heads']['real']
    source=pins([*sources(),Path(__file__),path,OUT/'evaluation/tokens.pt',OUT/'evaluation/frames_truth.pt',BASE/'snap_bank_readers.pt',rp,Path(C.__file__),Path(scroll.__file__)])
    dest=OUT/f'evaluation/{a.arm}_s{a.seed}_u{a.update if a.arm!="parent" else 0:04d}.pt'
    if dest.exists():assert load(dest)['source_sha256']==source;print('evaluation already complete');return
    w=world(a.seed,path).eval();before=digest(w);assert not any(isinstance(x,torch.nn.modules.batchnorm._BatchNorm) for x in w.modules());begin=time.time();result={}
    for cap in (15,63):
        arms={q:dict(hud=torch.empty(R,M,16,16),tile=torch.empty(R,M,16,63,dtype=torch.long),mob={r:torch.empty(R,M,16,63,3,dtype=torch.bool) for r in ('bank','real')},
                     shift=torch.empty(R,M,16,dtype=torch.long)) for q in ('teacher','recursive')}
        g=torch.Generator().manual_seed(2026101950);causal=None
        for i in range(0,R,4):
            n=min(4,R-i);hist=[tok[i:i+n,j].float().repeat_interleave(M,0).cuda() for j in range(63)]
            for k in range(16):
                end=63+k;start=end-cap;ac=F.pad(acts[i:i+n,start:end],(0,1)).repeat_interleave(M,0).cuda();noise=DM.draw_noise((n*M,1),g)[0].cuda();gum=TM.draw_gumbel((n*M,1),g)[0].cuda()
                for q in ('teacher','recursive'):
                    ctx=(tok[i:i+n,start:end].float().repeat_interleave(M,0).cuda() if q=='teacher' else torch.stack(hist[-cap:],1))
                    fr=torch.cat([ctx,torch.zeros_like(ctx[:,:1])],1);b,h=w.backbone_full(fr,ac)
                    if causal is None:
                        altered=fr.clone();altered[:,-1]=1.2345;bb,_=w.backbone_full(altered,ac);causal=float((b[:,-2]-bb[:,-2]).abs().max());assert causal==0
                    # Root-only completion is frame-separable; avoids evaluating unused completion frames.
                    nxt=w.complete(fr[:,-2:-1],ac[:,-2:-1],b[:,-2:-1],h[:,-2:-1],noise,gum)[0][:,0].float()
                    z=dec(nxt.half().cpu().float().reshape(n,M,81,192),bank,head)
                    for key in ('hud','tile'):arms[q][key][i:i+n,:,k]=z[key]
                    for r in ('bank','real'):arms[q]['mob'][r][i:i+n,:,k]=z['mob'][r]
                    arms[q]['shift'][i:i+n,:,k]=scroll.estimate(ctx[:,-1].half().cpu().float().reshape(n,M,81,192),nxt.half().cpu().float().reshape(n,M,81,192))
                    if q=='recursive':hist.append(nxt)
                    if k==0 and q=='teacher':first=nxt.clone()
                    if k==0 and q=='recursive':assert torch.equal(first,nxt)
            if i==0 or (i+n)%40==0:print(json.dumps(dict(stage='memory_evaluation',arm=a.arm,seed=a.seed,update=a.update,cap=cap,done=i+n,total=R,seconds=time.time()-begin)),flush=True)
        result[str(cap)]=arms
    assert digest(w)==before
    # Real-token reader ceiling computed with the exact same local functions.
    real=dec(tok[:,62:79].float(),bank,head)
    save(dest,dict(complete=True,seed=a.seed,arm=a.arm,update=0 if a.arm=='parent' else a.update,M=M,results=result,real=real,
        causal_future_effect=causal,BN_modules=0,world_digest_before=before,world_digest_after=digest(w),precision='FP32/IEEE; decoded after common FP16 cache rounding',
        source_sha256=source,seconds=time.time()-begin))
    print(json.dumps(dict(stage='memory_evaluation_complete',path=str(dest),seconds=time.time()-begin)),flush=True)
if __name__=='__main__':run()
