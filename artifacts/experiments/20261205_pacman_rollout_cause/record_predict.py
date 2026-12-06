"""Use real next-token targets to train tolerance at the affected record reader."""
import copy
import json

import numpy as np
import torch

from .record_fit import D,DEV,H,M,OUT,R,TR,compare,physical,training_panel


@torch.no_grad()
def collect(model,cfg,feedback=False,diffuse_record=False,lag_latest=False):
    eps,sites=training_panel(cfg)
    tape=[]
    for j in range(0,len(sites),6):
        local=sites[j:j+6]
        n=len(local)
        rng=np.random.default_rng(121681+j)
        fix=D.fixation_prior(rng,(n,H))
        warms=[]
        for e,s in local:
            _,w=R.game_pass(model,cfg,eps,e,rng,[s])
            warms.append(w[s])
        cache,carry,bp,factual,_=R.stack([R.move(w,DEV) for w in warms])
        synthetic=factual
        previous=None
        first=torch.zeros(n,1,dtype=torch.bool,device=DEV)
        gen=torch.Generator(device=DEV).manual_seed(121682+j)
        c=TR.tensors(D.gather(eps,[[(e,q+1,s+t,*fix[q,t]) for t in range(H)] for q,(e,s) in enumerate(local)]),DEV)
        with TR.autocast(DEV,cfg):
            obs=model.perception(c["frames"],c["fixation"])
            for t in range(H):
                sl=lambda z:z[:,t:t+1]
                look=sl(c["fixation"])
                xs=tuple(sl(z) for z in obs.parts())
                actual=M.Percept(*xs,look)
                pa=sl(c["prev_action"])
                belief=model.belief.memory(bp)
                mem=belief,factual[:,None]
                if t>=2:
                    value=(xs,(factual[:,None],synthetic[:,None]),belief,pa,look,
                           tuple(z for pair in cache["kv"] for z in pair))
                    tape.append(tuple(tuple(q.cpu() for q in x) if isinstance(x,tuple) else x.cpu() for x in value))
                if lag_latest:
                    p=xs[0] if previous is None else previous
                    previous=xs[0]
                elif diffuse_record:
                    signal=cfg["edm"]["shortcut"]["context_signal"]/model.denoiser.k_max
                    p=(1-signal)*torch.randn(xs[0].shape,device=DEV,generator=gen)+signal*xs[0]
                else:
                    proposal=(belief,synthetic[:,None]) if feedback else mem
                    p=physical(model,cfg,actual,pa,proposal,look,cache,gen)
                cache=M.context_pass(model.denoiser,xs,pa,mem,look,cache,cfg,gen)
                _,truth=model.record.scan(model.record.input(xs[0],xs[1],look),first,factual)
                _,wrong=model.record.scan(model.record.input(p,xs[1],look),first,factual if lag_latest else synthetic)
                factual,synthetic=truth[:,0],wrong[:,0]
                emb=model.belief.percept_embed(actual,truth)
                seq=model.belief.tokens(emb,*(sl(c[k]) for k in ("reward","terminated","action")))
                y,carry=model.belief(seq,carry)
                bp=y[:,1:]
        print("paired train prefixes",min(j+n,len(sites)),len(sites),flush=True)
    cat=lambda values:torch.cat(tuple(values),0)
    results=[]
    for i in range(len(tape[0])):
        val=tape[0][i]
        results.append(tuple(cat(x[i][k] for x in tape) for k in range(len(val)))
                       if isinstance(val,tuple) else cat(x[i] for x in tape))
    return tuple(results)


def fit(model,cfg,original,bank,corrupt):
    reader=copy.deepcopy(original).train().requires_grad_(True)
    den=model.denoiser
    den.record_read=reader
    opt=torch.optim.AdamW(reader.parameters(),lr=1e-4,weight_decay=.01)
    rnd=torch.Generator().manual_seed(121775)
    gen=torch.Generator(device=DEV).manual_seed(121776)
    size=len(bank[2])
    losses=[]
    for u in range(320):
        idx=torch.randint(size,(12,),generator=rnd)
        get=lambda x:x[idx].to(DEV)
        x0=tuple(get(x) for x in bank[0])
        rr=tuple(get(x) for x in bank[1])
        if corrupt and u%2==0:
            record=rr[1]
        else:
            record=rr[0]
        belief,pa,look=(get(x) for x in bank[2:5])
        kv=[tuple(get(x) for x in bank[-1][i:i+2]) for i in range(0,len(bank[-1]),2)]
        ctx=dict(t=den.window,kv=kv)
        k=den.k_max
        sig=torch.randint(k,(2,*pa.shape),device=DEV,generator=gen)
        a,b=tuple(s.float()/k for s in sig)
        noise=[]
        for s,z in zip((a,b,a),x0):
            m=s.reshape(*s.shape,*([1]*(z.ndim-s.ndim)))
            noise.append(m*z+(1-m)*torch.randn(z.shape,device=DEV,generator=gen))
        code=tuple(M.shortcut_code(z,k.bit_length()-1,k) for z in sig)
        with TR.autocast(DEV,cfg):
            pred=den.step(tuple(noise),code,pa,(belief,record),look,ctx)[0]
            # Real clean target in every lane, including samples with perturbed memory.
            slope,offset=cfg["edm"]["shortcut"]["ramp"]
            terms=[((x.float()-y.float()).square().flatten(2).sum(-1)*(offset+slope*s)).mean()
                   for x,y,s in zip(pred,x0,(a,b,a))]
            loss=sum(terms)/sum(z[0,0].numel() for z in x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
        if (u+1)%80==0:
            losses.append(float(loss))
            print("fit",corrupt,u+1,losses[-1],flush=True)
    return reader.eval().requires_grad_(False),losses


def main():
    torch.set_num_threads(2)
    model,cfg=R.load()
    model.requires_grad_(False)
    bank=collect(model,cfg)
    original=model.denoiser.record_read
    clean,c=fit(model,cfg,original,bank,False)
    robust,v=fit(model,cfg,original,bank,True)
    z=compare(model,cfg,{"native":original,"clean_control":clean,"robust_record":robust},"record_predict_rows.npz")
    (OUT/"record_predict.json").write_text(json.dumps(dict(clean=c,robust=v,report=z),indent=2)+"\n")
    torch.save(robust.state_dict(),OUT/"record_predict_reader.pt")
    print({k:[r["hits"][j] for j in (0,4,9)] for k,r in z.items()},flush=True)


if __name__=="__main__":
    main()
