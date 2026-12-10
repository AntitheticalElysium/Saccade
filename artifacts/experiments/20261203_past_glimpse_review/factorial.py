"""Four paired crop/recurrence branches on the original route panel."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
R=importlib.import_module("artifacts.experiments.20261203_past_glimpse_route.route")
M, TR, E, A, DEV = R.M,R.TR,R.E,R.A,R.DEV
BASE=Path(__file__).resolve().parent
OUT=BASE/"run"
ORDER=("ff","bf","fb","bb")


@torch.no_grad()
def batch(model,cfg,ep,rows,edit=None,seed_offset=0):
    c,obs=ep["c"],ep["obs"]
    den=model.denoiser
    n=len(rows)
    ii=torch.arange(n,device=DEV)
    ts=torch.tensor([r[0] for r in rows],device=DEV)
    fix=R.C.CENTRES.to(DEV)[[r[1] for r in rows]]
    at=lambda z,j:z[0,ts+j][:,None]
    with TR.autocast(DEV,cfg):
        crop=M.crop(c["frames"][0,ts],fix)
        blurred=E.blurred_crop(crop,model.perception.acuity)
        if edit is not None:
            keep,ix=edit
            painted=crop.clone()
            painted[ix] = torch.where(keep,blurred[ix],crop[ix])
            blurred=painted
        g={k:E.fovea(model.perception,x) for k,x in (("f",crop),("b",blurred))}
        mem={}
        for k,gp in g.items():
            e=ep["emb"].expand(n,-1,-1).clone()
            e[ii,ts]=model.belief.percept_embed(M.Percept(obs.p[0,ts],gp,obs.v[0,ts],fix),ep["rst"][0,ts])
            tokens=model.belief.tokens(e,*(c[k].expand(n,-1) for k in ("reward","terminated","action")))
            y,_=model.belief(tokens,model.belief.initial(n,DEV))
            b=torch.cat([torch.zeros_like(y[:,:1]),y[:,1::2][:,:-1]],1)[ii,ts+1][:,None]
            mem[k]=(model.belief.memory(b),at(ep["rin"],1),b[:,0])
            # Before the crop both histories must emit the same prior.
            pre=y[ii,ts*2-1]
            if k=="f":
                pre_f=pre
                history=torch.cat([torch.zeros_like(y[:,:1]),y[:,1::2][:,:-1]],1)
            else:
                assert torch.equal(pre,pre_f)
        gen=torch.Generator(device=DEV).manual_seed(120331+int(ts[0])+seed_offset)
        cache=den.new_cache()
        memory=model.belief.memory(history)
        for j in range(-8,0):
            cache=M.context_pass(den,tuple(at(z,j) for z in obs.parts()),at(c["prev_action"],j),
                    (memory[ii,ts+j][:,None],at(ep["rin"],j)),at(obs.fix,j),cache,cfg,gen)
        common_draw=gen.get_state()
        written={}
        for k,gp in g.items():
            gen.set_state(common_draw)
            written[k]=M.context_pass(den,(at(obs.p,0),gp[:,None],at(obs.v,0)),at(c["prev_action"],0),
                                      (memory[ii,ts][:,None],at(ep["rin"],0)),fix[:,None],cache,cfg,gen)
        shapes=[z.shape[2:] for z in obs.parts()]
        p0=torch.randn((n,1,*shapes[0]),device=DEV,generator=gen)
        g0=torch.zeros((n,1,*shapes[1]),device=DEV)
        v0=torch.randn((n,1,*shapes[2]),device=DEV,generator=gen)
        _,ev,_=M.shortcut_ladder(cfg)
        code=torch.full((n,1),M.shortcut_code(0,ev,den.k_max),device=DEV)
        cells=torch.arange(81,device=DEV).expand(n,-1)
        truth=at(c["frames"],1)[:,0]
        side=truth.shape[1]//9
        pix=truth.reshape(n,9,side,9,side,3).transpose(2,3).reshape(n,81,-1)
        xs,pp,dr=[],[],[]
        for source,belief in ORDER:
            b,r,bp=mem[belief]
            out,_=den.step((p0,g0,v0),code,at(c["prev_action"],1),(b,r),at(obs.fix,1),written[source])
            p,v=out[0][:,0],out[2][:,0]
            xs.append(p.float())
            pp.append((p.float()-at(obs.p,1)[:,0].float()).square().mean(-1))
            dr.append(M.pixel_nll(*model.pixels(model.tsp.predict(bp,p,v,cells),v,cells),pix).mean(-1))
        # Response relative to both fine, in latent units rather than error units.
        movement=[(x-xs[0]).square().mean(-1).sqrt() for x in xs]
        return dict(p=torch.stack(pp,1).cpu().numpy(),rgb=torch.stack(dr,1).cpu().numpy(),
                    movement=torch.stack(movement,1).cpu().numpy())


def metrics(z):
    n=len(z["ep"])
    groups={"uniform":(z["kind"]==0,np.ones((n,81),bool)),
            "night_mob":((z["kind"]==2)&z["night"],z["occ"][:,0]),
            "stable_hud":((z["kind"]==1)&z["same"][:,0],np.broadcast_to(np.isin(np.arange(81),[63,64,65]),(n,81))),
            "map":(np.ones(n,bool),np.broadcast_to(np.arange(81)<63,(n,81)))}
    panel=A.Panel(z["ep"])
    compare={"route_at_fine_belief":(0,1),"route_at_blur_belief":(2,3),
             "belief_at_fine_route":(0,2),"both":(0,3)}
    out={}
    for key,(rows,cells) in groups.items():
        use=rows&cells.any(1)
        out[key]={}
        for metric in ("p","rgb"):
            mean=(z[metric]*cells[:,None]).sum(-1)/np.maximum(cells.sum(1)[:,None],1)
            out[key][metric]={j:panel.paired(mean[:,u],mean[:,v],use) for j,(u,v) in compare.items()}
            difference=(mean[:,1]-mean[:,0])-(mean[:,3]-mean[:,2])
            out[key][metric]["interaction_nll_or_mse"]=panel.mean(difference,use)
        delta=(z["movement"]*cells[:,None]).sum(-1)/np.maximum(cells.sum(1)[:,None],1)
        out[key]["route_displacement"]=panel.mean(delta[:,1],use)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--off",action="store_true")
    p.add_argument("--name",default="factorial")
    a=p.parse_args(ARGS)
    torch.set_num_threads(2)
    path=R.OUT/"route/chooser/model_3000.pt"
    model,cfg=R.load(path,not a.off)
    sub,eps,grids,offsets,L=E.readout_panel(cfg,a.smoke)
    rows=[]
    for e in range(len(eps)):
        cases,fix=R.probes(grids,e,L)
        if a.smoke: cases=cases[:5]
        item=R.episode(model,cfg,eps,e,fix,max(r[0] for r in cases)+R.K_AHEAD+2)
        for i in range(0,len(cases),R.BATCH):
            rr=cases[i:i+R.BATCH]
            z=batch(model,cfg,item,rr)
            night,occ,hud=R.labels_of(sub,grids,offsets,e,rr,R.K_AHEAD+1)
            z.update(ep=np.full(len(rr),e),t=np.array([x[0] for x in rr]),w=np.array([x[1] for x in rr]),
                     kind=np.array([x[2] for x in rr]),night=night,occ=occ,same=hud)
            rows.append(z)
        if e%8==0 or e+1==len(eps):
            print(e+1,len(eps),"peak GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)
    z={k:np.concatenate([s[k] for s in rows]) for k in rows[0]}
    np.savez(OUT/f"{a.name}.npz",**z)
    score=metrics(z)
    (OUT/f"{a.name}.json").write_text(json.dumps(score,indent=2)+"\n")
    print(json.dumps(score)[:3200],flush=True)
