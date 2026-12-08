"""Time the real optimizer loop with each causal eye variant."""
import argparse
from dataclasses import fields
import importlib
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
D = importlib.import_module("artifacts.experiments.20261204_eye_depth.depth")
P = importlib.import_module("artifacts.experiments.20261204_eye_overhead.pipeline")
SP = importlib.import_module("artifacts.experiments.20261123_step_costs.streaming_perf")
PF = importlib.import_module("artifacts.experiments.20261204_eye_depth.prefill")
T,R,E,M,C,TR,DEV = P.T,P.R,P.E,P.M,P.C,P.TR,P.DEV


def warm_cache(den, x, code, prev, mem, fix):
    tokens, angle = den.embed(x, mem, fix)
    cond = den.cond(code, prev)
    for block in den.blocks[:3]:
        tokens = block(tokens, cond, angle, None, None, den.phys)[0]
    block = den.blocks[3]
    shift, scale = block.mod(torch.nn.functional.silu(cond)).unsqueeze(2).chunk(6, -1)[:2]
    hidden = block.n1(tokens) * (1 + scale) + shift
    pos = torch.arange(tokens.shape[1], device=tokens.device)[:,None] * den.f_time
    _, k, v = block.attn.project(hidden, pos[None,:,None].expand(*tokens.shape[:3], -1))
    return tuple(z[:, -den.window:].contiguous() for z in (k, v))


class Selector:
    def __init__(self, name, layout=False, prefill=False, head=None, mixture=False):
        self.depth = int(name[1])
        self.temporal = name == "d4"
        self.past = name == "d2_prev"
        self.layout = layout and self.temporal
        self.prefill = prefill
        self.native = name=="d8_native"
        assert not prefill or not (self.temporal or self.past)
        self.head = head if head is not None else (T.scorer() if self.native else D.load_head(name))
        self.centres = C.CENTRES.to(DEV)
        self.mixture = torch.tensor(.8,device=DEV) if mixture else None
        self.audit = None
        self.record_tile = None
        self.graph = None

    def step(self, values, carry, extra, model, tau, fixed=()):
        values = (*values, *(getattr(row,f.name) for row in carry for f in fields(row)), *extra,*fixed)
        if self.graph is None:
            self.buffers = tuple(x.clone() for x in values)
            schema = [(type(row),len(fields(row))) for row in carry]
            den = model.denoiser
            self.angles = PF.angles(den,DEV) if self.prefill else None
            self.rotary = tuple(f(self.angles.unsqueeze(-3)) for f in (torch.cos,torch.sin)) \
                if self.prefill and self.native else None

            def execute():
                raw,pc,vc,g0,code,pa,pred,rin,rst,p,v,fix0,u,first,valid,reward,done,action,*tail = self.buffers
                state = []
                for cls, n in schema:
                    state.append(cls(*tail[:n]))
                    tail = tail[n:]
                extra = ()
                cache = None
                counts = None
                old = None
                if self.temporal:
                    key,val,pos,counts = tail
                    counts = torch.where(first | ~valid, 0, counts)
                    cache = dict(t=pos, kv=[(key,val)])
                elif self.depth==8:
                    cache = dict(t=0,kv=[(None,None),(None,None)])
                if self.past:
                    old = tail[0] * (~first & valid)[:,None,None]
                with torch.autocast(DEV.type,torch.bfloat16,cache_enabled=False):
                    mem = model.belief.memory((pred*(~first)[:,None])[:,None]),rin
                    if self.prefill:
                        field = PF.look(den,self.depth,tail[1:],self.angles,mem,tail[0],self.rotary)
                    else:
                        f,kept = D.prefix(den,(pc,g0,vc),code,pa,mem,fix0,self.depth,cache,counts,
                                          layout=self.layout)
                        field = f[0]
                    score = field if self.native else D.features(field,mem,old)
                    window,prob = R.pick(self.head,score,valid&~first,u,self.mixture)
                    fix = self.centres[window,None]
                    fine = E.fovea(model.perception,M.crop(raw,fix[:,0]))[:,None]
                    if self.temporal:
                        if self.layout:
                            new = R.commit_layout(den,g0+tau*fine,code,pa,fix,cache,kept,counts,depth=4)[0]
                        else:
                            new = D.cache_write(den,g0+tau*fine,code,pa,fix,pos,kept)
                        updated = tuple(torch.cat((tensor[:,1:],chunk),1) for tensor,chunk in zip((key,val),new))
                        extra = (*updated,pos+1,torch.where(valid,(counts+1).clamp(max=den.window),0))
                    if self.past:
                        extra = (D.previous(den,field,fine,fix)*valid[:,None,None],)
                    em = model.belief.percept_embed(M.Percept(p,fine,v,fix),rst)
                    tok = model.belief.tokens(em,reward,done,action)
                    y,state = R.belief_step(model,tok,tuple(state),first,True)
                return window,prob,y[:,1],state,extra,field

            self.graph,self.output = SP.capture(execute)
        torch._foreach_copy_(self.buffers,values)
        self.graph.replay()
        win,prob,pred,state,extra,self.last_field = self.output
        return win.clone(),prob.clone(),pred,state,extra

    @torch.no_grad()
    def __call__(self,model,cfg,chunk,a,obs,carry,belief,record,u,_,update,smoke):
        p,v = obs
        pre = cfg["data"]["context_prefix"]
        den = model.denoiser
        ctx = cfg["edm"]["shortcut"]["context_signal"]
        tau = ctx/den.k_max
        code = torch.full((len(p),1),M.shortcut_code(ctx,den.k_max.bit_length()-1,den.k_max),device=DEV)
        pn,vn,gn = P.original_noise(model,cfg,p,v,update)
        pc,vc = tau*p+pn,tau*v+vn
        extra = ()
        if self.record_tile is not None:
            assert self.prefill and not (self.temporal or self.past)
            return self.tiled(model,cfg,a,p,v,pc,vc,gn,code,carry,belief,record,u,tau)
        with TR.autocast(DEV,cfg):
            rin,rst = model.record.scan(model.record.input(p),a["first"],record)
            if self.prefill:
                full = slice(pre,None)
                static = PF.static(den,pc[:,full],vc[:,full],rin[:,full],
                                   code.expand(-1,pc.shape[1]-pre),a["prev_action"][:,full],self.depth)
                static = tuple(z.transpose(0,1).contiguous().unsqueeze(2) for z in static)
                positions = torch.arange(pre,pc.shape[1],device=DEV,dtype=torch.float32)
            if self.temporal or self.past:
                take = slice(0,pre) if self.temporal else slice(pre-1,pre)
                pf = a["fixation"][:,take]
                f = E.fovea(model.perception,M.crop(a["frames"][:,take].flatten(0,1),
                                                   pf.flatten(0,1))).unflatten(0,pf.shape[:2])
                prior = belief[:,take] * (~a["first"][:,take])[...,None]
                pm = model.belief.memory(prior),rin[:,take]
                cc = code.expand(-1,pf.shape[1])
                pa = a["prev_action"][:,take]
                x = pc[:,take],gn[:,take]+tau*f,vc[:,take]
                if self.temporal:
                    k,v_proj = warm_cache(den,x,cc,pa,pm,pf)
                    end = a["episode"][:,pre-1:pre]
                    valid = a["valid"][:,pre-den.window:pre] & (a["episode"][:,pre-den.window:pre]==end)
                    extra = (k,v_proj,torch.full((),float(pre),device=DEV),valid.sum(1))
                else:
                    field = D.prefix(den,x,cc,pa,pm,pf,2)[0][0]
                    extra = (D.previous(den,field,f,pf)*a["valid"][:,pre-1,None,None],)
        pred = belief[:,pre]
        looks,probs = [],[]
        for t in range(pre,p.shape[1]):
            sl = lambda z: z[:,t:t+1].contiguous()
            args = (a["frames"][:,t].contiguous(),sl(pc),sl(vc),sl(gn),code,sl(a["prev_action"]),
                    pred,sl(rin),sl(rst),sl(p),sl(v),sl(a["fixation"]),u[:,t-pre].contiguous(),
                    a["first"][:,t].contiguous(),a["valid"][:,t].contiguous(),
                    *(sl(a[k]) for k in ("reward","terminated","action")))
            fixed = (positions[t-pre],*(z[t-pre] for z in static)) if self.prefill else ()
            snapshot = None if self.audit is None else self.audit.before(t,carry,pred)
            win,prob,pred,carry,extra = self.step(args,carry,extra,model,tau,fixed)
            if snapshot is not None:
                self.audit.after(t,snapshot,self.last_field,(sl(pc),sl(gn),sl(vc)),sl(rst))
            looks.append(win)
            probs.append(prob)
        return torch.stack(looks,1),torch.stack(probs,1)

    def tiled(self,model,cfg,a,p,v,pc,vc,gn,code,carry,belief,record,u,tau):
        """Carry the same coarse record and belief, materializing small record tiles."""
        den=model.denoiser
        pre=cfg["data"]["context_prefix"]
        pred=belief[:,pre]
        looks,probs=[],[]
        positions=torch.arange(p.shape[1],device=DEV,dtype=torch.float32)
        for left in range(0,p.shape[1],self.record_tile):
            right=min(left+self.record_tile,p.shape[1])
            s=slice(left,right)
            with TR.autocast(DEV,cfg):
                rin,rst=model.record.scan(model.record.input(p[:,s]),a["first"][:,s],record)
                record=rst[:,-1].clone()
                static=PF.static(den,pc[:,s],vc[:,s],rin,code.expand(-1,right-left),
                                 a["prev_action"][:,s],self.depth)
                static=tuple(z.transpose(0,1).contiguous().unsqueeze(2) for z in static)
            for t in range(max(pre,left),right):
                rel=t-left
                sl=lambda z:z[:,t:t+1].contiguous()
                current_rin=rin[:,rel:rel+1].contiguous()
                current_rst=rst[:,rel:rel+1].contiguous()
                args=(a["frames"][:,t].contiguous(),sl(pc),sl(vc),sl(gn),code,sl(a["prev_action"]),
                      pred,current_rin,current_rst,sl(p),sl(v),sl(a["fixation"]),u[:,t-pre].contiguous(),
                      a["first"][:,t].contiguous(),a["valid"][:,t].contiguous(),
                      *(sl(a[k]) for k in ("reward","terminated","action")))
                fixed=(positions[t],*(z[rel] for z in static))
                snapshot=None if self.audit is None else self.audit.before(t,carry,pred)
                win,prob,pred,carry,_=self.step(args,carry,(),model,tau,fixed)
                if snapshot is not None:
                    self.audit.after(t,snapshot,self.last_field,(sl(pc),sl(gn),sl(vc)),current_rst)
                looks.append(win)
                probs.append(prob)
            del rin,rst,static
        return torch.stack(looks,1),torch.stack(probs,1)


def run(name,label,layout,prefill):
    T.OUT = D.OUT/f"timing_{label or name}"
    T.UPDATES = 7
    if name != "chooser":
        T.live_looks = Selector(name,layout,prefill)
    T.run("chooser" if name=="chooser" else "learned",False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant",choices=("chooser",*D.ARMS,*D.DEEP,"d8_native","d4_empty_long"))
    parser.add_argument("--label")
    parser.add_argument("--layout",action="store_true")
    parser.add_argument("--prefill",action="store_true")
    args = parser.parse_args(ARGS)
    run(args.variant,args.label,args.layout,args.prefill)
