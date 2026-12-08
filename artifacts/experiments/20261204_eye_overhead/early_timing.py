"""Price the early read with the real crop and recurrent update."""
import argparse
from dataclasses import fields
import importlib
import sys

import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
P=importlib.import_module("artifacts.experiments.20261204_eye_overhead.pipeline")
V=importlib.import_module("artifacts.experiments.20261204_eye_overhead.early")
T,R,E,M,C,TR,DEV=P.T,P.R,P.E,P.M,P.C,P.TR,P.DEV
OUT=V.OUT


class EarlyScan:
    def __init__(self,head,steps):
        self.head=head
        self.steps=steps
        self.graph=None

    def step(self,args,model,cfg,carry):
        state=tuple(getattr(c,f.name) for c in carry for f in fields(c))
        values=(*args,*state)
        if self.graph is None:
            self.buffers=tuple(t.clone() for t in values)
            kinds=[(type(c),len(fields(c))) for c in carry]
            self.centers=C.CENTRES.to(DEV)

            def advance():
                raw,pc,vc,g0,code,prev,pred,rin,rst,p,v,dummy,u,first,valid,rew,done,act,*tail=self.buffers
                memo=[]
                for cls,n in kinds:
                    memo.append(cls(*tail[:n]))
                    tail=tail[n:]
                carry=tuple(memo)
                looks,prob=[],[]
                with torch.autocast(DEV.type,torch.bfloat16,cache_enabled=False):
                    for i in range(self.steps):
                        sl=lambda x:x[:,i:i+1].contiguous()
                        new=first[:,i].contiguous()
                        memory=(model.belief.memory((pred*(~new)[:,None])[:,None]),sl(rin))
                        x=tuple(sl(q) for q in (pc,g0,vc))
                        feature=V.reduced_field(model.denoiser,x,sl(code),sl(prev),memory,sl(dummy))
                        w,pi=R.pick(self.head,feature,valid[:,i].contiguous()&~new,u[:,i].contiguous())
                        fix=self.centers[w,None]
                        fine=E.fovea(model.perception,M.crop(raw[:,i].contiguous(),fix[:,0]))[:,None]
                        em=model.belief.percept_embed(M.Percept(sl(p),fine,sl(v),fix),sl(rst))
                        tok=model.belief.tokens(em,sl(rew),sl(done),sl(act))
                        y,carry=R.belief_step(model,tok,carry,new,True)
                        pred=y[:,1]
                        looks.append(w)
                        prob.append(pi)
                    return torch.stack(looks,1),torch.stack(prob,1),pred,carry

            sp=importlib.import_module("artifacts.experiments.20261123_step_costs.streaming_perf")
            self.graph,self.out=sp.capture(advance)
        for a,b in zip(self.buffers,values):
            a.copy_(b)
        self.graph.replay()
        w,pi,pred,carry=self.out
        return w.clone(),pi.clone(),pred,carry


def selector(steps):
    ck=torch.load(OUT/"early_head.pt",map_location=DEV,weights_only=True)
    head=T.F.Readout(len(ck["mean"])).to(DEV).eval().requires_grad_(False)
    head.load_state_dict(ck["model"])
    engine=EarlyScan((head,ck["mean"],ck["std"],ck["temp"]),steps)

    @torch.no_grad()
    def choose(model,cfg,chunk,a,obs,carry,belief,record,u,_,update,smoke):
        p,v=obs
        pre=cfg["data"]["context_prefix"]
        den=model.denoiser
        ctx=cfg["edm"]["shortcut"]["context_signal"]
        tau=ctx/den.k_max
        code=torch.full((len(p),1),M.shortcut_code(ctx,den.k_max.bit_length()-1,den.k_max),device=DEV)
        pn,vn,gn=P.original_noise(model,cfg,p,v,update)
        with TR.autocast(DEV,cfg):
            rin,rst=model.record.scan(model.record.input(p),a["first"],record)
        pred=belief[:,pre]
        chosen,prob=[],[]
        assert (p.shape[1]-pre)%steps==0
        for t in range(pre,p.shape[1],steps):
            sl=lambda z:z[:,t:t+steps]
            args=(sl(a["frames"]),tau*sl(p)+sl(pn),tau*sl(v)+sl(vn),sl(gn),code.expand(-1,steps),
                  sl(a["prev_action"]),pred,sl(rin),sl(rst),sl(p),sl(v),sl(a["fixation"]),
                  u[:,t-pre:t-pre+steps],sl(a["first"]),sl(a["valid"]),
                  *(sl(a[k]) for k in ("reward","terminated","action")))
            w,q,pred,carry=engine.step(args,model,cfg,carry)
            chosen.append(w)
            prob.append(q)
        return torch.cat(chosen,1),torch.cat(prob,1)

    return choose


def compare():
    import json
    import numpy as np
    model,cfg,_=T.B.load()
    s,streams,_=P.B.fixed_input(model,cfg)
    st=(s["carry"],s["cache"],s["record"])
    fns=(selector(1),selector(8))
    output=[]
    update=T.BASE_UPDATE+129
    for i in range(3):
        chunk=streams.next(T.STEPS)
        a=TR.tensors(chunk,DEV)
        with torch.no_grad(),TR.autocast(DEV,cfg):
            obs=E.periphery(model.perception,a["frames"])
        u=torch.rand((len(obs[0]),T.STEPS),device=DEV,dtype=torch.float64,
                    generator=torch.Generator(device=DEV).manual_seed(T.SEED+update+i))
        one,block=[f(model,cfg,chunk,a,obs,*st,u,None,update+i,False) for f in fns]
        vals=dict(chunk=i,changed=int((one[0]!=block[0]).sum()),total=one[0].numel(),
                  max_probability=float((one[1]-block[1]).abs().max()),resets=int(np.sum(chunk["first"][:,8:])))
        print(vals,flush=True)
        output.append(vals)
    (OUT/"early_block_parity.json").write_text(json.dumps(output,indent=2)+"\n")


def run(steps,output):
    T.UPDATES=7
    T.OUT=OUT/(output or "early_timing")
    T.live_looks=selector(steps)
    T.run("learned",False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--block",type=int,choices=(1,8),default=1)
    p.add_argument("--output")
    p.add_argument("--check-block",action="store_true")
    a=p.parse_args(ARGS)
    if a.check_block:
        torch.set_num_threads(2)
        compare()
    else:
        run(a.block,a.output)
