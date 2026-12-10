"""Causal test of one fine addend in the canonical spatial memory."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
Q = importlib.import_module("artifacts.experiments.20261203_place_canonical.parity")
E = importlib.import_module("artifacts.experiments.20261202_eye_finetune.eye")
A = importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.analyse")
M, D, TR, CH, DEV = Q.M, Q.D, Q.TR, E.C, Q.DEV
OUT = Path(__file__).resolve().parent/"run"
MODES = ("fine","blur","ablated","empty","oracle_fine","oracle_blur","stale_belief")


def fixation(cell):
    legal = CH.WIN.numpy()
    w = np.flatnonzero((legal < 63).all(1)&(legal==cell).any(1))
    return int(w[np.flatnonzero(legal[w,4]==cell)[0]]) if np.any(legal[w,4]==cell) else int(w[0])


def panel(grids):
    bank = []
    rng = np.random.default_rng(120360)
    offsets = np.stack(np.meshgrid(np.arange(7)-3,np.arange(9)-4,indexing="ij"),-1).reshape(63,2)
    for e, d in enumerate(grids):
        last = {}
        results = []
        for t in range(144):
            coords = d["pos"][t]+offsets
            block = d["view"][t].reshape(-1)
            clear = d["grid"][t].reshape(-1)==0
            clear[31] = False
            for j,xy in enumerate(coords):
                key = tuple(xy.tolist())
                if key in last and clear[j] and 0<=key[0]<64 and 0<=key[1]<64:
                    before, oldcell, content, before_clear = last[key]
                    if before>=8 and 8<=t-before<=64 and content==block[j] and before_clear:
                        results.append((e,before,t,oldcell,j))
                last[key]=(t,j,block[j],clear[j])
        # Fix the bank by episode, independently of any prediction.
        if results:
            chosen = results[int(rng.integers(len(results)))]
            bank.append(chosen)
    return sorted(bank,key=lambda v:v[2])


def night_panel(grids, labels, offsets):
    """Current legal crop has a hostile that persists to the first eligible read."""
    bank = []
    rng = np.random.default_rng(120365)
    near = (np.abs(np.arange(63)//9-3)+np.abs(np.arange(63)%9-4))<=3
    lag = 5
    for e, g in enumerate(grids):
        view = g["grid"].reshape(-1,63)
        pos = g["pos"]
        light = labels["s_light"][offsets[e]:offsets[e]+len(view)]
        cases = []
        for t in np.flatnonzero((light[:250]<.5) & (np.arange(250)>=16)):
            q = t+lag
            delta = pos[t]-pos[q]
            for j in np.flatnonzero(near & np.isin(view[t],(1,3))):
                y,x = np.array([j//9,j%9])+delta
                if 0<=y<7 and 0<=x<9 and view[q,y*9+x]==view[t,j]:
                    cases.append((e,int(t),int(q),int(j),int(y*9+x)))
        if cases:
            bank.append(cases[int(rng.integers(len(cases)))])
    return sorted(bank,key=lambda v:v[2])


class SourceStream(M.PlaceStream):
    collect = False
    fine_values = None

    def commit(self):
        if self.collect:
            self.fine_values = [store.phi_v(h[:,:,M.N:M.N+M.G]).float()
                                for store,h in zip(self.mem.stores,self.capture)]
        super().commit()


def slice_cache(cache, sel):
    return {"t":cache["t"],"kv":[(k[sel],v[sel]) if k is not None else (None,None) for k,v in cache["kv"]]}


class FixedRead(M.PlaceReads):
    def __init__(self, mem, reads, fix):
        super().__init__(mem, reads)
        self.fix = fix

    def look(self, fix):
        assert torch.equal(fix, self.fix)


def oracle_read(mem, base, source, a, sel, src, dst, fix):
    rows = torch.arange(len(sel),device=DEV)
    reads = {}
    for s,value in enumerate(base.values):
        original = value[sel].clone().unflatten(-1,(M.SLOTS,mem.c))
        donor = source[a][s][sel].unflatten(-1,(M.SLOTS,mem.c))
        original[rows,0,dst] = donor[rows,0,src]
        reads[s] = mem.tokens(original.flatten(-2),fix)
    return FixedRead(mem,reads,fix)


@torch.no_grad()
def evaluate_batch(model,cfg,eps,grids,cases,draws):
    den, mem = model.denoiser, model.denoiser.place
    n = len(cases)
    ep, source, target, src_cell, dst_cell = np.array(cases).T
    end = int(target.max())+1
    fixes = np.full((n,end,2),4,np.int64)
    for i in range(n):
        fixes[i,source[i]]=CH.CENTRES[fixation(src_cell[i])].numpy()
        fixes[i,target[i]]=CH.CENTRES[fixation(dst_cell[i])].numpy()
    raw = D.gather(eps,[[(int(e),i+1,t,*fixes[i,t]) for t in range(end)] for i,e in enumerate(ep)])
    c = TR.tensors(raw,DEV)
    pos = torch.from_numpy(np.stack([grids[e]["pos"][:end]-grids[e]["pos"][0] for e in ep])).to(DEV)
    uid = c["episode"][:,:1]
    stream = {"fine":SourceStream(mem,n,DEV)}
    parent = stream["fine"]
    cache = den.new_cache()
    seen = {}
    route_original = mem.route
    def route(*args):
        ret = route_original(*args)
        seen["last"] = ret
        return ret
    mem.route = route
    rows_out = [dict(ep=int(e),source=int(s),target=int(t),src=int(sc),dst=int(dc),read_delta=None)
                for e,s,t,sc,dc in cases]
    cohort = ("fine","blur","ablated")
    with TR.autocast(DEV,cfg):
        obs = model.perception(c["frames"],c["fixation"])
        rin, rst = model.record.scan(obs.p,c["first"],model.record.zero(n,DEV))
        x = obs.parts()
        y,_ = model.belief(model.belief.tokens(model.belief.percept_embed(obs,rst),c["reward"],
                                              c["terminated"],c["action"]),model.belief.initial(n,DEV))
        pre = torch.cat([torch.zeros_like(y[:,:1]), y[:,1::2][:,:-1]],1)
        beliefs = model.belief.memory(pre)
        donors = [{s:torch.zeros((n,1,M.SLOTS*mem.c),device=DEV) for s in range(len(mem.stores))} for _ in range(2)]
        for t in range(end):
            ts = torch.full_like(uid,t)
            fix = obs.fix[:,t:t+1]
            pa = c["prev_action"][:,t:t+1]
            pos_t = pos[:,t:t+1]
            cond = (beliefs[:,t:t+1],rin[:,t:t+1])
            for arm,store in stream.items():
                store.read(pos_t,ts,uid,fix)
                if arm=="fine":
                    support,aux = seen["last"]
            if len(stream)>1:
                before = torch.as_tensor((t-source>=0)&(t-source<=mem.window), device=DEV)
                if before.any():
                    for arm in cohort[1:]:
                        for a,b in zip(parent.values,stream[arm].values):
                            assert torch.equal(a[before],b[before]), (t,arm,source.tolist())
                first = np.flatnonzero(t-source==mem.window+1)
                for i in first:
                    rows_out[i]["first_write_state_delta"]=float((parent.Wd[i]-stream["ablated"].Wd[i]).norm())
            at = np.flatnonzero(target==t)
            if len(at):
                sel = torch.as_tensor(at,device=DEV)
                same_fix = fix[sel]
                no_j = torch.arange(len(sel),device=DEV)
                src = torch.as_tensor(src_cell[at],device=DEV)
                dst = torch.as_tensor(dst_cell[at],device=DEV)
                own_cond = tuple(z[sel] for z in cond)
                hist = slice_cache(cache,sel)
                xy = {(int(a),int(b)):(int(s),int(g)) for a,b,s,g in zip(aux.lane,aux.dst,aux.src,aux.group)} if aux is not None else {}
                for j,i in enumerate(at):
                    rec = rows_out[i]
                    rec["native_pose_supported"]=bool(support[i,0])
                    rec["aligned_from_source"]=False
                    if (i,dst_cell[i]) in xy:
                        so, gr = xy[i,dst_cell[i]]
                        with torch.autocast(DEV.type,enabled=False):
                            phase = mem.location.phase(pos[i,source[i]][None].float())[0]
                        rec["aligned_from_source"]=bool(so==src_cell[i] and torch.allclose(phase,aux.g_phase[gr],atol=1e-5))
                    err = torch.stack([(a[i,0].unflatten(0,(M.SLOTS,mem.c))[dst_cell[i]]-
                                        b[i,0].unflatten(0,(M.SLOTS,mem.c))[dst_cell[i]]).norm()
                                       for a,b in zip(parent.values,stream["blur"].values)])
                    rec["read_delta"]=err.tolist()
                    rec["source_delta"]=[float((donors[0][s][i,0].unflatten(0,(M.SLOTS,mem.c))[src_cell[i]]-
                                                donors[1][s][i,0].unflatten(0,(M.SLOTS,mem.c))[src_cell[i]]).norm()) for s in donors[0]]
                places = {arm:FixedRead(mem,{s:r[sel] for s,r in stream[arm].reads.items()},same_fix) for arm in cohort}
                places["oracle_fine"] = oracle_read(mem,parent,donors,0,sel,src,dst,same_fix)
                places["oracle_blur"] = oracle_read(mem,parent,donors,1,sel,src,dst,same_fix)
                with torch.autocast(DEV.type,enabled=False):
                    qkey = [mem.feature(k,mem.location.phase(pos_t[sel])) for k in parent.reads]
                zero = {s:mem.tokens(q@mem.stores[s].W2_0.T,same_fix) for s,q in enumerate(qkey)}
                places["empty"]=FixedRead(mem,zero,same_fix)
                places["stale_belief"]=places["fine"]
                query_cond={mode:own_cond for mode in MODES}
                query_cond["stale_belief"]=(beliefs[sel,max(0,t-16):max(0,t-16)+1],own_cond[1])
                focal = (M.window(same_fix)[:,0]==dst[:,None]).long().argmax(1)
                assert torch.equal(M.window(same_fix)[no_j,0,focal],dst)
                for draw in range(draws):
                    vals = {}
                    for mode in MODES:
                        gen = torch.Generator(device=DEV).manual_seed(120370 + draw*500+t)
                        z = M.sample(den,[z.shape[2:] for z in x], pa[sel],query_cond[mode],
                                     same_fix,hist,cfg,gen,place=places[mode])
                        if mode=="fine":
                            base = z
                        per = (z[0][:,0].float()-x[0][sel,t].float()).square().mean(-1)
                        fine = (z[1][:,0].float()-x[1][sel,t].float()).square().mean(-1)
                        pix = M.cell_pixels(M.crop(c["frames"][sel,t],same_fix[:,0])).float()/127.5-1
                        rec = model.pixels.mean(model.tsp.reconstruct(z[1][:,0],z[2][:,0],M.window(same_fix)[:,0])).float()
                        p = (rec-pix).square().mean(-1)
                        shift = (z[0][:,0].float()-base[0][:,0].float()).square().mean(-1).sqrt()
                        vals[mode]=torch.stack((per[no_j,dst],fine[no_j,focal],p[no_j,focal],per[:,:63].mean(1),shift[no_j,dst]),1).cpu().numpy()
                    for j,i in enumerate(at):
                        for mode in MODES:
                            rows_out[i].setdefault(mode,[]).append(vals[mode][j].tolist())
            if t+1==end:
                continue
            selected = torch.as_tensor(source==t,device=DEV)
            if selected.any() and len(stream)==1:
                stream.update({arm:parent.fork() for arm in cohort[1:]})
            noise = torch.Generator(device=DEV).manual_seed(120364+t)
            chosen_obs = tuple(z[:,t:t+1] for z in x)
            if selected.any():
                replica = parent.fork()
                cut = M.crop(c["frames"][:,t],fix[:,0])
                g = E.fovea(model.perception,E.blurred_crop(cut,model.perception.acuity))[:,None]
                blur = (chosen_obs[0],torch.where(selected[:,None,None,None],g,chosen_obs[1]),chosen_obs[2])
                M.context_pass(den,blur,pa,cond,fix,cache,cfg,torch.Generator(device=DEV).manual_seed(120364+t),place=replica)
            parent.collect=bool(selected.any())
            cache = M.context_pass(den,chosen_obs,pa,cond,fix,cache,cfg,noise,place=parent)
            common, tag = parent.pending[-1]
            for arm in cohort[1:]:
                if arm not in stream:
                    continue
                branch = stream[arm]
                writes = []
                for s,(k,v,w) in enumerate(common):
                    alternate = v
                    if selected.any():
                        if arm=="blur":
                            altk,lv,_=replica.pending[-1][0][s]
                            assert torch.equal(k,altk)
                            alternate = torch.where(selected[:,None,None],lv,v)
                            donors[0][s][selected]=v[selected]
                            donors[1][s][selected]=alternate[selected]
                        else:
                            visible = torch.where(selected[:,None,None,None],parent.fine_values[s],0.)
                            canvas = torch.zeros_like(v).unflatten(-1,(M.SLOTS,mem.c))
                            rc=M.window(fix)[...,None].expand(-1,-1,-1,mem.c)
                            alternate = v-canvas.scatter(2,rc,visible).flatten(-2)
                    writes.append((k,alternate,w))
                branch.pending.append((writes,tag))
                branch.seen = parent.seen
    mem.route=route_original
    return rows_out


def report(rows):
    ep = np.array([r["ep"] for r in rows])
    panel = A.Panel(ep)
    metrics = ("coarse_cell","fine_cell","rgb_cell","map","coarse_delta")
    fit = {arm:np.array([r[arm] for r in rows]).mean(1) for arm in MODES}
    out = {"cases":len(rows),"route_from_source":int(sum(r["aligned_from_source"] for r in rows)),
           "wrote_at_delay":int(sum(r.get("first_write_state_delta",0)>0 for r in rows)),
           "read_delta_median":np.median([r["read_delta"] for r in rows],axis=0).tolist(),
           "source_delta_median":np.median([r["source_delta"] for r in rows],axis=0).tolist()}
    for u,v in (("fine","blur"),("fine","ablated"),("fine","empty"),("oracle_fine","oracle_blur"),("fine","stale_belief")):
        out[f"{u}_vs_{v}"] = {k:panel.paired(fit[u][:,i],fit[v][:,i],np.ones(len(ep),bool))
                               for i,k in enumerate(metrics[:4])}
        out[f"{u}_vs_{v}"]["mean_generated_coarse_change"] = float((fit[v][:,4] if u=="fine" else np.zeros(1)).mean()) if u=="fine" else None
    return out


def run(args):
    torch.set_num_threads(2)
    start=torch.load(E.ROOT/E.CFG["start"],map_location="cpu",weights_only=False,mmap=True)
    w=torch.load(Q.WEIGHTS,map_location="cpu",weights_only=True,mmap=True)
    assert w["update"]==3000
    model,cfg=Q.canonical(start,w["model"])
    model.eval()
    labels,eps,grids,offsets,_=E.readout_panel(cfg,False)
    bank=night_panel(grids,labels,offsets) if args.night_mobs else panel(grids)
    if args.cases:
        bank=bank[:args.cases]
    print("bank",len(bank),"last target",max(c[2] for c in bank),flush=True)
    rows=[]
    for i in range(0,len(bank),args.batch):
        rows+=evaluate_batch(model,cfg,eps,grids,bank[i:i+args.batch],args.draws)
        print("completed",len(rows),"peak GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)
    rec=report(rows)
    (OUT/f"{args.name}_rows.json").write_text(json.dumps(rows,indent=2)+"\n")
    (OUT/f"{args.name}.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(json.dumps({k:v for k,v in rec.items() if k in ("cases","wrote_at_delay","route_from_source","read_delta_median","source_delta_median")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cases",type=int,default=0)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--draws",type=int,default=3)
    p.add_argument("--name",default="spatial")
    p.add_argument("--night-mobs",action="store_true")
    run(p.parse_args(ARGS))
