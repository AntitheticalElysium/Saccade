"""Independent night-threat bank enriched for actual impending damage."""
import json
import importlib

import numpy as np
import torch

Dg = importlib.import_module("artifacts.experiments.20261203_fine_memory_danger.danger")
N, R = Dg.N, Dg.R
M, D, CH, E, OUT = N.M, N.D, N.CH, N.E, Dg.OUT


def make_bank():
    S2 = importlib.import_module("artifacts.experiments.20261119_s2.s2")
    G = importlib.import_module("saccade.eval.gates")
    S = importlib.import_module("saccade.eval.s1")
    prior = torch.load(N.C.OUT/"dev.pt",mmap=True,weights_only=True)["source"]
    original = dict(np.load(S.LABELS/"s0_dev_labels.npz"))
    hold = set(map(tuple,prior))
    eligible = [i for i,row in enumerate(zip(original["ep_shard"],original["ep_slot"]))
                if tuple(row) not in hold and original["ep_T"][i]>=256]
    sub = S2.sublabels(original,np.asarray(eligible))
    grids = G.episode_grids(sub)
    eps = S.episodes(sub)
    off = np.r_[0,np.cumsum(sub["ep_T"]+1)]
    rng = np.random.default_rng(120371)
    mapwins = np.flatnonzero((CH.WIN.numpy()<63).all(1))
    win = CH.WIN.numpy()[mapwins]
    dist = np.abs(np.arange(63)//9-3)+np.abs(np.arange(63)%9-4)
    groups = [[],[]]
    for e in rng.permutation(len(eps)):
        grid = grids[e]["grid"][:256].reshape(256,63)
        hostile = ((grid==1)|(grid==3)) & (dist<=3)
        legal = hostile[:,win].sum(-1)
        light = sub["s_light"][off[e]:off[e]+256]
        available = (legal.max(1)>0) & (light<.5)
        available[:16]=False
        available[252:]=False
        hp = grids[e]["body"][:256,0]
        damage = np.r_[hp[1:]<hp[:-1],False]
        rows = [np.flatnonzero(available & (damage==flag)) for flag in (False,True)]
        for flag, rr in enumerate(rows):
            if len(rr):
                t = int(rng.choice(rr[light[rr]<=np.quantile(light[rr],.33)]))
                best = np.flatnonzero(legal[t]==legal[t].max())
                w = int(mapwins[int(rng.choice(best))])
                groups[flag].append((int(e),t,w))
    assert all(groups), "the independent bank needs both event strata"
    return eps, sorted(groups[0][:208]+groups[1][:208],key=lambda x:x[1]),list(map(len,groups))


@torch.no_grad()
def capture(model, cfg, eps, bank):
    dev = next(model.parameters()).device
    obs_out, meta = [],[]
    gen = np.random.default_rng(120372)
    for i in range(0,len(bank),6):
        group=bank[i:i+6]
        e,t,w=np.asarray(group).T
        end=int(t.max())+1
        fixes=CH.CENTRES[gen.integers(49,size=(len(t),end))]
        recs=[[(int(ep),j+1,s,*fixes[j,s].tolist()) for s in range(end)] for j,ep in enumerate(e)]
        c=E.TR.tensors(D.gather(eps,recs),dev)
        encoded=N.C.P.encode(model,c["frames"].flatten(0,1),c["fixation"].flatten(0,1))
        obs=M.Percept(*(a.unflatten(0,(len(t),end)) for a in encoded.parts()),c["fixation"])
        _,rec=model.record.scan(obs.p,c["first"],model.record.zero(len(t)))
        tok=model.belief.tokens(model.belief.percept_embed(obs,rec),c["reward"],c["terminated"],c["action"])
        carry=model.belief.initial(len(t),dev)
        last=0
        for tt in np.unique(t):
            at=np.flatnonzero(t==tt)
            _,carry=model.belief(tok[:,2*last:2*tt],carry)
            last=tt
            fix=CH.CENTRES[w[at]].to(dev)
            g = M.crop(c["frames"][at,tt],fix)
            gp = E.fovea(model.perception,torch.cat([g,E.blurred_crop(g,model.perception.acuity)]))
            p,v=obs.p[at,tt],obs.v[at,tt]
            p2=M.Percept(p.repeat(2,1,1),gp,v.repeat(2,1),fix.repeat(2,1))
            emb=model.belief.percept_embed(p2,rec[at,tt].repeat(2,1,1))
            data={j:c[j][at] for j in ("reward","terminated","action")}
            y,_=N.C.P.step(model,emb,data,int(tt),E.doubled(M.carry_rows(carry,at)),2)
            cells=M.window(fix)
            values=dict(g=torch.stack(gp.chunk(2),1),
                periphery=p.gather(1,cells[...,None].expand(-1,-1,p.shape[-1])),lighting=v,
                corrected=torch.stack(y[:,0].chunk(2),1),predicted=torch.stack(y[:,1].chunk(2),1))
            obs_out.append({key:value.float().cpu() for key,value in values.items()})
            meta.append(dict(ep=torch.as_tensor(e[at]),ts=torch.as_tensor(t[at]),win=torch.as_tensor(w[at]),cells=cells.cpu()))
        if i%60==0:
            print("capture", i+len(group), "/",len(bank),flush=True)
    d={k:torch.cat([a[k] for a in meta]) for k in meta[0]}
    d["source"]=[(p.shard,p.slot) for p in eps]
    z={k:torch.cat([a[k] for a in obs_out]).float() for k in obs_out[0]}
    return d,z


def test(d,z,support,model,output_name):
    tr,x,l = Dg.load("train")
    dev = Dg.labels(d,"dev")
    use = (tr["cells"]<63).flatten()
    xx=R.features(tr,x,"g")[use]
    fx=R.features(d,z,"g")
    witnesses=torch.stack([Dg.fit(xx,l["hostile"].flatten()[use],fx,s,True) for s in (120350,120351)])
    cls=(witnesses>=0).reshape(2,-1,9,2)
    valid=dev["hostile"] & (d["cells"]<63)
    spatial = ((d["cells"]//9-3).abs()+(d["cells"]%9-4).abs())<=3
    new=(cls[:,:,:,0].all(0)&(~cls[:,:,:,1]).all(0)&valid&spatial).any(1).numpy()
    known=(cls[:,:,:,1].all(0)&valid&spatial).any(1).numpy()&~new
    panel=R.P.Panel(d["ep"].numpy())
    inp=Dg.risk_x(d,z,"belief")
    hazard=Dg.fit(Dg.risk_x(tr,x,"belief"),l["drop"],inp,120355,False)
    errors=Dg.nll(hazard,dev["drop"])
    with torch.no_grad():
        b=z["predicted"]
        lp=model.outcome.bin_logp(model.outcome.features(b,None))
        risk=lp[...,model.outcome.bin_value<-.025].logsumexp(-1).exp()
        true_bins=model.outcome.bin_of(dev["reward"].float())
        nll=-lp.gather(-1,true_bins[:,None,None].expand(-1,2,1))[...,0]
    out=dict(support=support, total=len(new))
    for name, mask in (
        ("all",np.ones(len(new),bool)),("qualified",new),("readable",known),
        ("qualified_damage",new&dev["drop_next"].numpy()),("qualified_no_damage",new&~dev["drop_next"].numpy()),
        ("readable_damage",known&dev["drop_next"].numpy())):
        rec = {"n":int(mask.sum()),"episodes":len(np.unique(d["ep"][mask])),
               "damage":int(dev["drop_next"][mask].sum()),"negative_reward":int((dev["reward"][mask]<-.025).sum())}
        if mask.any():
            for k in ("corrected","predicted"):
                rec[f"{k}_l2"]=panel.mean((z[k][:,0]-z[k][:,1]).norm(dim=-1).numpy(),mask)
            rec["risk_shift"]=panel.mean((risk[:,0]-risk[:,1]).numpy(),mask)
            rec["reward_pair"]=panel.paired(*nll.numpy().T,mask)
            rec["health_pair"]=panel.paired(*errors.T,mask)
        out[name]=rec
    (OUT/f"{output_name}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    eps,bank,support=make_bank()
    print("support no drop / drop episodes",support,"cases",len(bank),flush=True)
    model,cfg,_=E.load("start")
    device=next(model.parameters()).device
    if device.type=="cpu":
        M.FunctionalMamba3.forward=N.C.P.REF.mamba3_cpu
    with E.TR.autocast(device,cfg):
        d,z=capture(model,cfg,eps,bank)
    test(d,z,support,model.cpu(),"near_native" if device.type=="cuda" else "near")
