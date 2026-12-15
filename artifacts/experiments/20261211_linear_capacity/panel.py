"""Read trained bank payloads and test rank reduction with matched real acquisitions and diffusion noise."""
from pathlib import Path
from types import MethodType
from unittest.mock import patch
import argparse
import json
import time

import numpy as np
import torch
from saccade import data as D, model as M, train as T

HERE=Path(__file__).resolve().parent
OUT=HERE/"run"
OLD=HERE.parent/"20261208_ap1_handoff_speed/run/trained_memory"
CK=OLD/"native/weights.pt"
P=8
OFF=np.stack((np.arange(63)//9-3,np.arange(63)%9-4),1)


def load_world(checkpoint=CK):
    cfg=T.load_cfg()
    model=M.M0(cfg)
    model.load_state_dict(torch.load(checkpoint,weights_only=False,mmap=True,map_location="cpu")["model"])
    return cfg,model.cuda().eval().requires_grad_(False)


def fit(cfg,mem):
    eps=D.load_split(cfg)["train"]
    pos=np.concatenate([D.position(cfg["memory"]["sensor"],ep,np.arange(ep.T+1)) for ep in eps])
    unique,count=np.unique(pos,axis=0,return_counts=True)
    theta=mem.location.phase(torch.as_tensor(unique,device="cuda"))
    U=[];stats=[]
    for s in range(4):
        k=mem.feature(s,theta).double()
        gram=k.T@(k*torch.as_tensor(count,device="cuda")[:,None])
        w,u=torch.linalg.eigh(gram)
        U.append(u.flip(1).float().cpu())
        mass=w.flip(0).cumsum(0)/w.sum()
        stats.append({str(r):float(mass[r-1]) for r in (16,32,64,96,128,192,256)})
    torch.save(torch.stack(U),OUT/"basis.pt")
    (OUT/"fit.json").write_text(json.dumps(dict(episodes=len(eps),frames=len(pos),distinct=len(unique),mass=stats),indent=2))


def compress(mem,rank,random=False,bases=None,isometric=False):
    if bases is None: bases=torch.load(OUT/"basis.pt",map_location="cpu",weights_only=True)
    if random:
        gen=torch.Generator().manual_seed(260312)
        bases=torch.stack([torch.linalg.qr(torch.randn(256,rank,generator=gen)).Q for _ in mem.stores])
    for s,st in enumerate(mem.stores):
        B=bases[s,:,:rank].contiguous().to(st.W2_0.device)
        # A JL control retains key inner products in expectation in the
        # sketch. Use the same map on the prior to preserve its read in expectation.
        B=B*(np.sqrt(256/rank) if isometric else 1.)
        st.register_buffer("basis",B)
        st.W2_0=torch.nn.Parameter((st.W2_0.detach()@B).contiguous(),requires_grad=st.W2_0.requires_grad)
    def feature(self,s,th):
        with torch.autocast(th.device.type,enabled=False):
            return M.PlaceMemory.feature(self,s,th)@self.stores[s].basis
    def empty(self,n,prefix,device):
        # Allocate exactly the requested shape without materializing a wide covariance.
        st=self.stores[0]
        original=st.W1.out_features
        st.W1.out_features=rank
        try: return M.PlaceMemory.empty(self,n,prefix,device)
        finally: st.W1.out_features=original
    mem.feature=MethodType(feature,mem)
    mem.empty=MethodType(empty,mem)


def labels(ep,n,offset,raw):
    pos=raw[offset:offset+n].astype(int)
    last={};visits={};previous=[]
    for t,xy in enumerate(pos):
        cells=xy+OFF;ok=((cells>=0)&(cells<64)).all(1)
        keys=[tuple(v) for v in cells.tolist()]
        gaps=np.array([t-last.get(k,-100000) for k in keys])
        seen=(gaps<=t)&ok
        archived=seen&(gaps>8)
        for k,present in zip(keys,ok):
            if present: last[k]=t
        x=tuple(xy.tolist())
        supported=t-visits.get(x,t)>=5
        visits.setdefault(x,t)
        previous.append(dict(archived=archived,shifted=archived & ~np.bool_(supported),exact=archived & np.bool_(supported),new=~seen & ok))
    return previous


@torch.no_grad()
def evaluate(cfg,world,mode,stress,replicate=False):
    mem=world.denoiser.place
    save_mode=mode
    if mode.startswith("stable-"):
        from .route_tags import enable
        enable(mem)
        mode=mode.removeprefix("stable-")
    if mode=="read_only":
        from .address_control import install
        native_chunk=mem.chunk
        install(mem)
        address_chunk=mem.chunk
        def two_reads(self,s,h,run):
            original=native_chunk(s,h,run)
            state,pending=run.snaps[s],run.pend[s]
            alternative=address_chunk(s,h,run)
            if not hasattr(run,"read_only_values"):run.read_only_values={}
            run.read_only_values[s]=self.tokens(alternative,run.fix)
            run.snaps[s],run.pend[s]=state,pending
            return original
        mem.chunk=MethodType(two_reads,mem)
    elif mode=="dictionary":
        from .address_control import install
        install(mem)
    elif mode=="packed":
        from .packed import install
        install(mem)
    elif mode!="native":
        random=mode.startswith(("random","jl"))
        compress(mem,int(mode.removeprefix("random").removeprefix("pca").removeprefix("jl")),random,isometric=mode.startswith("jl"))
    eligible=[e for e in D.load_split(cfg)["dev"] if e.T>=256]
    eps=[eligible[i] for i in np.random.default_rng(23912).choice(len(eligible),48,replace=False)]
    with np.load(T.ROOT/cfg["memory"]["sensor"]/"s0_dev_labels.npz") as z:
        spos=z["s_pos"]
        index=dict(zip(zip(z["ep_shard"],z["ep_slot"]),np.r_[0,np.cumsum(z["ep_T"]+1)[:-1]]))
    length=256
    if stress:
        length=1024
        extra=[e for e in eligible if e.T>=length and e not in eps]
        def load(e):
            st=index[e.shard,e.slot]
            return len(np.unique(spos[st:st+length],axis=0))
        eps=sorted(extra,key=load,reverse=True)[12:24] if replicate else sorted(extra,key=load,reverse=True)[:12]
        # Shared independent uniform looks on stress, to avoid using another eye on new episodes.
        tape=D.fixation_prior(np.random.default_rng(72605),(len(eps),length))
    else:
        tape=np.load(OLD/"initial/acquired100_looks.npy")
    tables=[labels(e,length,index[e.shard,e.slot],spos) for e in eps]
    dev=torch.device("cuda");den=world.denoiser
    sums=[];captures={};beg=time.perf_counter()
    for start in range(0,len(eps),4):
        n=4
        carry=world.belief.initial(n,dev);cache=torch.zeros(n,P+1,256,device=dev)
        record=world.record.zero(n,dev);state=mem.empty(n,P,dev)
        for left in range(0,length,64):
            recs=[[None if t<0 else (start+i,i+1,t,*tape[start+i,t]) for t in range(left-P,left+64)] for i in range(n)]
            c=D.gather(eps,recs,sensor=cfg["memory"]["sensor"])
            def scorer(den,x0,pa,memory,fixation,uid,valid,*args,place=None,**kw):
                gen=torch.Generator(device=dev).manual_seed(63617+start*37+left)
                # Collect the unmodified native payload before the original writer applies its solve.
                original=mem.chunk
                def collect(s,h,run):
                    if mode=="native" and not replicate and (start<12 or stress):
                        f=fixation[:,P:]
                        val=mem.value(s,h[:,P:],f)
                        with torch.autocast("cuda",enabled=False):
                            wt=mem.weight(s,val)
                        for i in range(n):
                            captures.setdefault((start+i,s),[]).append((val[i].cpu().half().numpy(),wt[i].cpu().numpy()))
                    return original(s,h,run)
                with patch.object(mem,"chunk",collect):
                    M.place_context(den,x0,pa,memory,fixation,uid,valid,place,cfg,gen)
                if left < (length-192 if stress else 64):return torch.zeros_like(valid,dtype=torch.float32)
                lane=torch.arange(n,device=dev).repeat_interleave(8)
                ti=P+torch.arange(3,64,8,device=dev).repeat(n)
                win=ti[:,None]+torch.arange(-P,1,device=dev)
                take=lambda z:z[lane[:,None],win]
                clean=tuple(take(z) for z in x0)
                with torch.autocast("cuda",enabled=False):
                    qs=[mem.feature(s,mem.location.phase(place.pos)) for s in range(4)]
                prior={s:mem.tokens((q@mem.stores[s].W2_0.T)*valid[...,None],fixation) for s,q in enumerate(qs)}
                actual_reads=place.read_only_values if mode=="read_only" else place.reads
                conds={k:M.PlaceReads(mem,{s:take(r) for s,r in rd.items()}) for k,rd in (("actual",actual_reads),("empty",prior))}
                ep=lane.cpu().numpy()+start;ts=ti.cpu().numpy()+left-P
                masks={k:np.stack([tables[i][t][k] for i,t in zip(ep,ts)]) for k in ("archived","exact","shifted","new")}
                out={"ep":ep,"ts":ts,**{k+"_count":m.sum(1) for k,m in masks.items()}}
                for level in (0,2,4,6):
                    sig=torch.full((len(ti),P+1),cfg["edm"]["shortcut"]["context_signal"],device=dev,dtype=torch.long)
                    sig[:,-1]=level;sc=sig.float()/den.k_max
                    code=M.shortcut_code(sig,torch.full_like(sig,den.k_max.bit_length()-1),den.k_max)
                    noisy=tuple(M._bcast(sc,z)*z.float()+(1-M._bcast(sc,z))*torch.randn(z.shape,device=dev,generator=gen) for z in clean)
                    args=(take(pa),tuple(take(z) for z in memory),take(fixation),take(uid),take(valid))
                    for arm,rd in conds.items():
                        pred=den(noisy,(code,code),*args,rd)
                        err=[(a[:,-1].float()-b[:,-1].float()).square() for a,b in zip(pred,clean)]
                        cell=err[0][:,:63].sum(-1).cpu().numpy()
                        error={"full":sum(z.flatten(1).sum(1) for z in err).cpu().numpy(),**{k:(cell*m).sum(1) for k,m in masks.items()}}
                        for k,v in error.items():out[arm+"_"+k]=out.get(arm+"_"+k,0)+(.1+.9*level/den.k_max)*v
                sums.append(out)
                return torch.zeros_like(valid,dtype=torch.float32)
            with patch.object(M,"shortcut_loss",scorer):
                _,carry,cache,record,state=T.p1_losses(world,c,carry,cache,None,cfg,np.zeros(n,bool),1,record=record,place=state)
        print(mode,stress,start+4,flush=True)
    panel="confirmation" if replicate else ("stress" if stress else "ordinary")
    np.savez_compressed(OUT/f"{panel}_{save_mode}.npz",**{k:np.concatenate([r[k] for r in sums]) for k in sums[0]})
    loads=[len(np.unique(spos[index[e.shard,e.slot]:index[e.shard,e.slot]+length],axis=0)) for e in eps]
    extra_stats={} if mode!="packed" else dict(capacity=mem.packed.capacity,persistent_bank_bytes=mem.packed.allocated,native_bank_bytes=mem.packed.budget)
    (OUT/f"{panel}_{save_mode}.json").write_text(json.dumps(dict(episode_keys=[e.key for e in eps],unique=loads,seconds=time.perf_counter()-beg,**extra_stats),indent=2))
    for (idx,s),parts in captures.items():
        where=OUT/"payload";where.mkdir(exist_ok=True)
        np.savez(where/f"{panel}_{idx}_{s}.npz",value=np.concatenate([a for a,b in parts]),weight=np.concatenate([b for a,b in parts]),
                 pos=D.position(cfg["memory"]["sensor"],eps[idx],np.arange(length)))
    print("complete",mode,panel,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode");parser.add_argument("--stress",action="store_true")
    parser.add_argument("--replicate",action="store_true")
    args=parser.parse_args();torch.set_num_threads(2)
    cfg,m=load_world(OLD/"seed2/native/weights.pt" if args.replicate else CK)
    if args.mode=="fit":
        with torch.no_grad():fit(cfg,m.denoiser.place)
    else:evaluate(cfg,m,args.mode,args.stress or args.replicate,args.replicate)
