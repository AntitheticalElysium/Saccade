"""Test batched validation of a provisional causal gaze sequence."""
import importlib
import json
import time

import numpy as np
import torch

P=importlib.import_module("artifacts.experiments.20261204_eye_overhead.pipeline")
B,T,R,OUT=P.B,P.T,P.R,P.OUT
E,M,D,TR,C,DEV=T.E,T.M,T.D,T.TR,T.C,T.DEV


class Sweep:
    def __init__(self,model,cfg,head,chunk,carry,belief,record,uniform,update):
        self.model,self.cfg,self.head=model,cfg,head
        self.den=model.denoiser
        self.pre=cfg["data"]["context_prefix"]
        self.ctx=cfg["edm"]["shortcut"]["context_signal"]
        self.tau=self.ctx/self.den.k_max
        self.a=TR.tensors(chunk,DEV)
        self.n,self.length=self.a["valid"].shape
        self.uniform=uniform
        self.centers=C.CENTRES.to(DEV)
        self.carry,self.belief=carry,belief
        with TR.autocast(DEV,cfg):
            self.p,self.v=E.periphery(model.perception,self.a["frames"])
            self.rin,self.rst=model.record.scan(model.record.input(self.p),self.a["first"],record)
            pnoise,vnoise,self.gnoise=P.original_noise(model,cfg,self.p,self.v,update)
            self.pc,self.vc=pnoise+self.tau*self.p,vnoise+self.tau*self.v
            prefix=M.crop(self.a["frames"][:,:self.pre],self.a["fixation"][:,:self.pre])
            self.g_prefix=E.fovea(model.perception,prefix.flatten(0,1)).unflatten(0,(self.n,self.pre))
        self.code=torch.full((self.n,self.length),M.shortcut_code(self.ctx,self.den.k_max.bit_length()-1,
                              self.den.k_max),device=DEV)
        newfirst=self.a["first"][:,self.pre:]
        self.segment=newfirst.long().cumsum(1).repeat_interleave(2,1)
        self.active=self.a["valid"][:,self.pre:]&~newfirst

    @torch.no_grad()
    def __call__(self,look):
        den,model,pre=self.den,self.model,self.pre
        fxy=self.centers[look]
        fix=torch.cat((self.a["fixation"][:,:pre],fxy),1)
        with TR.autocast(DEV,self.cfg):
            crop=M.crop(self.a["frames"][:,pre:],fxy)
            fine=E.fovea(model.perception,crop.flatten(0,1)).unflatten(0,(self.n,self.length-pre))
            embeds=model.belief.percept_embed(M.Percept(self.p[:,pre:],fine,self.v[:,pre:],fxy),
                                               self.rst[:,pre:])
            tok=model.belief.tokens(embeds,*(self.a[x][:,pre:] for x in ("reward","terminated","action")))
            y,_=model.belief(tok,self.carry,self.segment)
            pred=torch.cat((self.belief,y[:,1::2][:,:-1]),1)*(~self.a["first"])[...,None]
            memory=model.belief.memory(pred),self.rin
            g=torch.cat((self.g_prefix,fine),1)*self.tau+self.gnoise
            xs=(self.pc,g,self.vc)
            # Same training-form causal masks and physical/fine split.
            # Read the final physical residuals before pixel prediction.
            out=[]
            hook=den.final_norm.register_forward_hook(lambda _,args,z:out.append(z[:,pre:,:M.N,:]))
            try:
                den(xs,self.code,self.a["prev_action"],memory,fix,self.a["episode"],self.a["valid"])
            finally:
                hook.remove()
            read=R.read_tokens(out[0].flatten(0,1))
        w,prob=R.pick(self.head,read,self.active.flatten(),self.uniform.flatten())
        return w.view_as(look),prob.unflatten(0,look.shape)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model,cfg,_=T.B.load()
    state,stream,_=B.fixed_input(model,cfg)
    head=T.scorer()
    obs=(state["carry"],state["cache"],state["record"])
    out=[]
    base_update=T.BASE_UPDATE+129
    for i in range(3):
        update=base_update+i
        chunk=stream.next(T.STEPS)
        u=torch.rand((16,T.STEPS),generator=torch.Generator(device=DEV).manual_seed(T.SEED+update),
                     device=DEV,dtype=torch.float64)
        seq=B.rollout(model,cfg,chunk,*obs,u,head,update,"graph",graph=B.graph_for("graph",model,cfg,head))
        sweep=Sweep(model,cfg,head,chunk,*obs,u,update)
        w,p=sweep(seq["chosen"])
        reference=dict(choices_different=int((w!=seq["chosen"]).sum()),
                       max_probability_delta=float((p-seq["prob"]).abs().max()))
        raw=chunk["fixation"][:,sweep.pre:]
        provisional=torch.as_tensor((raw[...,0]-1)*7+raw[...,1]-1,device=DEV)
        curve=[]
        for j in range(8):
            torch.cuda.synchronize()
            start=time.perf_counter()
            w,p=sweep(provisional)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            curve.append(dict(iteration=j+1,sec=elapsed,changed_since_last=int((w!=provisional).sum()),
                              changed_vs_streaming=int((w!=seq["chosen"]).sum())))
            if not curve[-1]["changed_since_last"]:
                break
            provisional=w
        out.append(dict(chunk=i,reference=reference,curve=curve,stream_s=seq["elapsed"]))
        print(json.dumps(out[-1]),flush=True)
        fix=C.CENTRES.to(DEV)[seq["chosen"]].cpu().numpy()
        for j,hist in enumerate(stream.hist):
            stream.hist[j]=[(*x[:3],*fix[j,-len(hist)+k]) for k,x in enumerate(hist)]
        obs=(seq["carry"],seq["belief"],seq["record"])
        (OUT/"parallel.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
