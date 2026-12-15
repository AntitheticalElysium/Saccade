"""Exact sparse-key block RLS with deferred covariance materialization."""
import argparse
import importlib
import json
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

HM = importlib.import_module("artifacts.experiments.20261128_memory_fit.memory")
DEV = HM.DEV
HERE = Path(__file__).resolve().parent
DIM = 2048
BUDGET = 2.0
FRAMES = 25_600_000
PENDING = 64


def symmetric(matrix):
    return (matrix + matrix.transpose(-1, -2)) * .5


def factors(h, ph, weight):
    """Given PH^T, return the innovation factor and its small Cholesky."""
    innovation = symmetric(h @ ph) + torch.diag_embed(weight.reciprocal())
    lower, info = torch.linalg.cholesky_ex(innovation, check_errors=False)
    u = torch.linalg.solve_triangular(lower, ph.transpose(1, 2), upper=False).transpose(1, 2)
    return u, lower, info


def update_values(w, h, y, u, lower):
    residual = torch.linalg.solve_triangular(lower, y - h @ w.transpose(1, 2), upper=False)
    return w + residual.transpose(1, 2) @ u.transpose(1, 2)


def dense(p, w, h, y, weight):
    u, lower, info = factors(h, p @ h.transpose(1, 2), weight)
    return symmetric(p - u @ u.transpose(1, 2)), update_values(w, h, y, u, lower), info


def pack(h, support):
    # HaSH's activation is nonnegative. Include every nonzero, and pad with zeros.
    return h.topk(support, dim=-1, sorted=False)


def base_times_key(p, indices, strengths):
    lanes = torch.arange(p.shape[0], device=p.device)[:, None, None]
    rows = p[lanes, indices]
    return (rows * strengths[..., None]).sum(-2).transpose(1, 2)


def deferred(base, pending, w, h, y, weight, packed):
    ph = base_times_key(base, packed[1], packed[0])
    if pending.shape[-1]:
        ph = ph - pending @ (h @ pending).transpose(1, 2)
    u, lower, info = factors(h, ph, weight)
    return torch.cat((pending, u), -1), update_values(w, h, y, u, lower), info


def consolidate(base, u):
    return symmetric(base - u @ u.transpose(1, 2))


def state(lanes, width, value, dtype=torch.float32):
    base = torch.eye(width, device=DEV, dtype=dtype).expand(lanes, -1, -1).contiguous() / HM.EPS**2
    w = torch.zeros(lanes, value, width, device=DEV, dtype=dtype)
    return base, w


@torch.no_grad()
def support_max(mem):
    """All phases of the tested scaffold, including room-offset changes."""
    period = 420
    linear = torch.arange(period**2, device=DEV)
    counts = []
    zero = torch.zeros(1, 2, dtype=torch.long, device=DEV)
    for cells in linear.split(8192):
        g = HM.grid((cells // period)[None], (cells % period)[None], zero)
        counts.append((mem.hippo(g) > 0).sum(-1).flatten())
    counts = torch.cat(counts).float()
    ceiling = int(counts.max())
    stats = dict(max=ceiling, mean=float(counts.mean()), median=float(counts.median()),
                 p99=float(torch.quantile(counts, .99)), phase_count=period**2)
    return ceiling, stats


def device_time(fn, warm=2, repeats=5):
    for _ in range(warm):
        fn()
    rows = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        clock = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        rows.append((time.perf_counter() - clock, torch.cuda.max_memory_allocated()/2**30))
    return tuple(map(statistics.median, zip(*rows)))


@torch.no_grad()
def benchmark():
    torch.manual_seed(28321)
    lanes, value, steps = 32, 98, 48
    mem = HM.Memory(lanes, DIM, value, torch.float32, "spatial", symmetric=True)
    support, stats = support_max(mem)
    support = 1 << (support - 1).bit_length()
    print("SCAFFOLD", stats, "packed support", support, flush=True)
    offset = torch.randint(0,420,(lanes,2),device=DEV)
    # Continuously moving local windows from the actual scaffold, with a
    # fixed pseudorandom set of accepted cells in each window.
    row = torch.randint(3,61,(lanes,1),device=DEV)
    col = torch.randint(4,60,(lanes,1),device=DEV)
    features = []
    for _ in range(steps):
        row = (row+torch.randint(-1,2,row.shape,device=DEV)).clamp(3,60)
        col = (col+torch.randint(-1,2,col.shape,device=DEV)).clamp(4,59)
        features.append(mem.hippo(HM.grid(row+HM.KR, col+HM.KC, offset)))

    targets = torch.randn(steps,lanes,63,value,device=DEV)
    order = torch.rand(steps,lanes,63,device=DEV).argsort(-1)
    p0,w0=mem.P,mem.W
    results = {"support":stats,"support_padded":support,"forward":[]}
    for rank in (0,1,2,4,8,16,63):
        ids = order[...,:rank]
        hs = torch.stack(features).gather(2, ids[...,None].expand(-1,-1,-1,DIM))
        ys = targets.gather(2, ids[...,None].expand(-1,-1,-1,value))
        ws = torch.ones(lanes,rank,device=DEV)
        for method in ("dense","deferred") if 0 < rank <= 16 else ("dense",):
            def once(check=False):
                p,w = p0,w0
                pending = p[..., :0]
                codes = []
                for h,y,query in zip(hs,ys,features):
                    pred = query @ w.transpose(1,2)   # identical logical read, before this write
                    if rank == 0:
                        continue
                    if method == "dense":
                        p,w,info=dense(p,w,h,y,ws)
                    else:
                        pending,w,info=deferred(p,pending,w,h,y,ws,pack(h,support))
                        if pending.shape[-1] >= PENDING:
                            p,pending=consolidate(p,pending),p[..., :0]
                    if check:
                        codes.append(info)
                if method == "deferred" and pending.shape[-1]:
                    p = consolidate(p,pending)
                if check and codes and bool(torch.stack(codes).any()):
                    raise RuntimeError("Non-SPD innovation during timing")
            once(check=True)
            t,peak=device_time(once,repeats=3)
            row=dict(method=method,accepted_slots=rank,lanes=lanes,steps=steps,
                     ms_per_stream_frame=1000*t/(lanes*steps),hours=t*FRAMES/(lanes*steps*3600),peak_gib=peak)
            results["forward"].append(row)
            print(row,flush=True)
    (HERE/"timings.json").write_text(json.dumps(results, indent=2)+"\n")


def chunk_prefix_reads(p, w, h, y, weight, query):
    """Exact reads at every prefix from one observation-space factorization.

    h/y/weights have time-major leading dimensions. query is
    [lane,time,query,key]. The accepted writes have already been supplied.
    """
    steps, lanes, rank, width = h.shape
    keys = h.transpose(0,1).reshape(lanes, -1, width)
    values = y.transpose(0,1).reshape(lanes, steps*rank, -1)
    weights = weight.transpose(0,1).reshape(lanes, -1)
    u, lower, info = factors(keys, p @ keys.transpose(1,2), weights)
    residual = torch.linalg.solve_triangular(lower, values-keys@w.transpose(1,2), upper=False)
    n_query = query.shape[2]
    q = query.reshape(lanes,steps*n_query,width)
    response = (q @ u).reshape(lanes,steps,n_query,steps*rank)
    times = torch.arange(steps,device=h.device)
    previous = times[:,None] > times.repeat_interleave(rank)[None,:]
    response = response.masked_fill(~previous[None,:,None,:],0).flatten(1,2)
    out = q@w.transpose(1,2) + response @ residual
    return out.reshape(lanes,steps,n_query,-1), u, residual, info


def gradient_check():
    # Fixed sparse keys. Differentiate continuous weights on accepted rows
    # and values through reads, with the only detach at the chunk boundary.
    torch.manual_seed(20261128)
    lanes,width,value,steps,rank = 3,64,8,45,3
    g = torch.Generator(device=DEV).manual_seed(2881)
    h = torch.randn(steps,lanes,rank,width,device=DEV,dtype=torch.float64,generator=g).relu()
    h = h * (torch.rand(h.shape,device=DEV,generator=g) < .15)
    h[7:10]=h[:3]
    y0=torch.randn(steps,lanes,rank,value,device=DEV,dtype=torch.float64,generator=g)
    a0=torch.randn(steps,lanes,rank,device=DEV,dtype=torch.float64,generator=g)
    q=torch.randn(steps,lanes,4,width,device=DEV,dtype=torch.float64,generator=g)
    support=int(h.count_nonzero(-1).max())
    p0,w0=state(lanes,width,value,torch.float64)

    def exercise(lazy):
        y,a=y0.clone().requires_grad_(True),a0.clone().requires_grad_(True)
        p,w,u=p0,w0,p0[..., :0]
        outputs=[]
        for i in range(steps):
            outputs.append(q[i] @ w.transpose(1,2))
            weight=F.softplus(a[i])+.01
            if lazy:
                u,w,code=deferred(p,u,w,h[i],y[i],weight,pack(h[i],support))
                if u.shape[-1] >= 17:
                    p,u=consolidate(p,u),p[..., :0]
            else:
                p,w,code=dense(p,w,h[i],y[i],weight)
            assert not bool(code.any())
        if u.shape[-1]:
            p=consolidate(p,u)
        prediction=torch.stack(outputs)
        grad=torch.autograd.grad(prediction.square().mean(),(a,y))
        return prediction,p,w,*grad
    def batched():
        y,a=y0.clone().requires_grad_(True),a0.clone().requires_grad_(True)
        out,u,res,code=chunk_prefix_reads(p0,w0,h,y,F.softplus(a)+.01,q.transpose(0,1))
        assert not bool(code.any())
        out=out.transpose(0,1)
        grad=torch.autograd.grad(out.square().mean(),(a,y))
        # A changed future write must not be visible in any earlier read.
        h2,y2,a2=h.clone(),y0.clone(),a0.clone()
        h2[22:]*=2; y2[22:]+=9; a2[22:]-=4
        changed,*_=chunk_prefix_reads(p0,w0,h2,y2,F.softplus(a2)+.01,q.transpose(0,1))
        assert (changed[:,:23] - out[:23].transpose(0,1)).abs().max()<1e-9
        return out,consolidate(p0,u),w0+res.transpose(1,2)@u.transpose(1,2),*grad

    ref,alt=exercise(False),exercise(True)
    block=batched()
    result={}
    for name,a,b in zip(("reads","inverse","value_weights","write_weight_grad","value_grad"),ref,alt):
        result[name]=float((a-b).norm()/a.norm().clamp_min(1e-15))
    for name,a,b in zip(("reads","inverse","value_weights","write_weight_grad","value_grad"),ref,block):
        result["chunk_"+name]=float(((a-b).norm()/a.norm().clamp_min(1e-15)).detach())
    assert max(result.values())<1e-8,result
    print("FP64",result,flush=True)
    (HERE/"gradient_check.json").write_text(json.dumps(result,indent=2)+"\n")


def train_cost(vectorized=False):
    torch.manual_seed(28910)
    results=[]
    for lanes,steps,rank in ((8,64,1),(8,64,2),(8,64,4),(2,256,2)):
        mem=HM.Memory(lanes,DIM,98,torch.float32,"spatial",symmetric=True)
        off=torch.randint(0,420,(lanes,2),device=DEV)
        n=steps*rank
        raw=mem.hippo(HM.grid(torch.randint(0,64,(lanes,n),device=DEV),
                              torch.randint(0,64,(lanes,n),device=DEV),off))
        hs=raw.reshape(lanes,steps,rank,DIM).transpose(0,1).contiguous()
        support=1 << (int(hs.count_nonzero(-1).max())-1).bit_length()
        # Fixed scaffold permits reusing the base product at every step of
        # this truncated training chunk. The per-write weights still learn.
        queries=mem.hippo(HM.grid(torch.randint(0,64,(lanes,63),device=DEV),
                                   torch.randint(0,64,(lanes,63),device=DEV),off))
        y=torch.randn(steps,lanes,rank,98,device=DEV)
        head=torch.nn.Linear(98,1,device=DEV)

        def one(validate=False):
            p,w,u=mem.P,mem.W,mem.P[...,:0]
            loss=y.new_zeros(())
            for h,v,weight in zip(hs,y,F.softplus(head(y)).squeeze(-1)+.01):
                loss=loss+(queries@w.transpose(1,2)).square().mean()
                u,w,_=deferred(p,u,w,h,v,weight,pack(h,support))
            loss.backward()
            if validate:
                assert torch.isfinite(loss) and all(p.grad.isfinite().all() for p in head.parameters())
            head.zero_grad(set_to_none=True)
            # The online state still commits every accepted write. The dense
            # covariance materializes only at the truncation boundary.
            with torch.no_grad():
                consolidate(p,u.detach())

        def batched_step(validate=False):
            p,w=mem.P,mem.W
            q=queries[:,None].expand(-1,steps,-1,-1)
            out,u,res,info=chunk_prefix_reads(p,w,hs,y,F.softplus(head(y)).squeeze(-1)+.01,q)
            out.square().mean().backward()
            if validate:
                assert not info.any() and torch.isfinite(out).all()
                assert all(p.grad.isfinite().all() for p in head.parameters())
            head.zero_grad(set_to_none=True)
            with torch.no_grad():
                consolidate(p,u.detach())
                w+res.detach().transpose(1,2)@u.detach().transpose(1,2)

        try:
            step = batched_step if vectorized else one
            step(validate=True)
            t,peak=device_time(step,warm=1,repeats=3)
            r=dict(lanes=lanes,steps=steps,accepted_slots=rank,
                   ms_per_stream_frame=1000*t/(lanes*steps),hours=t*FRAMES/(lanes*steps*3600),peak_gib=peak)
        except torch.OutOfMemoryError:
            r=dict(lanes=lanes,steps=steps,accepted_slots=rank,oom=True)
        print(r,flush=True)
        results.append(r)
    path = HERE / ("chunk_train_cost.json" if vectorized else "train_cost.json")
    path.write_text(json.dumps(results,indent=2)+"\n")


@torch.no_grad()
def real_trace():
    """Exact same predeclared 0–2 hard writes on the 32 longest panel episodes."""
    eps=HM.episodes()[-32:]
    lanes=len(eps)
    steps=max(len(p) for p,_ in eps)
    xy=torch.full((lanes,steps,2),-900,dtype=torch.long)
    values=torch.zeros((lanes,steps,63),dtype=torch.long)
    for i,(pos,blocks) in enumerate(eps):
        xy[i,:len(pos)]=torch.as_tensor(pos)
        values[i,:len(pos)]=torch.as_tensor(blocks.reshape(-1,63).astype("int64"))
    xy,values=xy.to(DEV),values.to(DEV)
    g=torch.Generator(device=DEV).manual_seed(11751)
    off=torch.randint(0,420,(lanes,2),device=DEV,generator=g)
    # Both branches see these same draws. They are independent of terrain.
    priority=torch.rand(lanes,steps,63,device=DEV,generator=g)
    desired=torch.randint(0,3,(lanes,steps,1),device=DEV,generator=g)
    mem=HM.Memory(lanes,DIM,HM.NS,torch.float32,"spatial",symmetric=True)
    ceiling,_=support_max(mem)
    p0,wp=mem.P,mem.W
    p,w,u=p0,wp,p0[...,:0]
    last=torch.full((lanes,64,64),-1,dtype=torch.long,device=DEV)
    last_write=last.clone()
    which=torch.arange(lanes,device=DEV)[:,None]
    stats=torch.zeros(8,dtype=torch.long,device=DEV)
    error=torch.zeros(2,dtype=torch.float64,device=DEV)
    max_err=torch.zeros((),device=DEV)
    finite_info=torch.zeros((),dtype=torch.int32,device=DEV)
    ww=torch.ones(lanes,2,device=DEV)
    actual_count=torch.zeros((),dtype=torch.long,device=DEV)
    start=time.monotonic()
    for t in range(steps):
        r,c=xy[:,t,:1]+HM.KR,xy[:,t,1:]+HM.KC
        valid=(r>=0)&(r<64)&(c>=0)&(c<64)
        h=mem.hippo(HM.grid(r.clamp(0,63),c.clamp(0,63),off))*valid[...,None]
        labels=values[:,t]
        a=h@wp.transpose(1,2)
        b=h@w.transpose(1,2)
        diff=(a-b).square()
        error+=torch.stack((diff.sum(dtype=torch.float64),a.square().sum(dtype=torch.float64)))
        max_err=torch.maximum(max_err,(a-b).abs().amax())
        rr,cc=r.clamp(0,63),c.clamp(0,63)
        prev=last[which,rr,cc]
        known=last_write[which,rr,cc]>=0
        archive=valid&(prev>=0)&(t-prev>8)
        ca,cb=a.argmax(-1)+1,b.argmax(-1)+1
        stats+=torch.stack((archive.sum(),(archive&(ca==labels)).sum(),(archive&(cb==labels)).sum(),
                            (archive&(ca==cb)).sum(),(archive&known).sum(),(archive&known&(ca==labels)).sum(),
                            (archive&known&(cb==labels)).sum(),(archive&known&(ca==cb)).sum()))
        ids=priority[:,t].masked_fill(~valid,-1).topk(2,-1).indices
        accept=valid.gather(1,ids)&(torch.arange(2,device=DEV)<desired[:,t])
        keys=h.gather(1,ids[...,None].expand(-1,-1,DIM))*accept[...,None]
        y=F.one_hot((labels.gather(1,ids)-1).clamp(0,HM.NS-1),HM.NS).float()*accept[...,None]
        p0,wp,info_a=dense(p0,wp,keys,y,ww)
        u,w,info_b=deferred(p,u,w,keys,y,ww,pack(keys,ceiling))
        if u.shape[-1]>=PENDING:
            p,u=consolidate(p,u),p[..., :0]
        finite_info|=info_a.bitwise_or(info_b).amax()
        li,cell=valid.nonzero(as_tuple=True)
        last[li,rr[li,cell],cc[li,cell]]=t
        lanes_idx,slot=accept.nonzero(as_tuple=True)
        cell=ids[lanes_idx,slot]
        last_write[lanes_idx,rr[lanes_idx,cell],cc[lanes_idx,cell]]=t
        actual_count+=accept.sum()
        if t%256==255:
            print("trace frame",t+1,"seconds",round(time.monotonic()-start,1),flush=True)
    names=("archived","dense_correct","deferred_correct","argmax_agreement",
           "archived_previously_written","dense_correct_previously_written",
           "deferred_correct_previously_written","argmax_agreement_previously_written")
    result=dict(zip(names,[int(v) for v in stats.tolist()]))
    result.update(episodes=lanes,steps=steps,accepted_writes=int(actual_count),
                  lane_frames=sum(len(pos) for pos,_ in eps), max_abs_read_difference=float(max_err),
                  relative_read_rms=float((error[0]/error[1]).sqrt()), non_spd=int(finite_info))
    assert result["non_spd"]==0 and result["relative_read_rms"]<.01,result
    print("REAL",result,flush=True)
    (HERE/"real_trace.json").write_text(json.dumps(result,indent=2)+"\n")


@torch.no_grad()
def real_chunk():
    """FP32 prefix solve versus sequential updates on long, repeated real keys."""
    eps=HM.episodes()[-2:]
    lanes=len(eps)
    steps=max(len(p) for p,_ in eps)
    xy=torch.full((lanes,steps,2),-900,dtype=torch.long)
    labels=torch.zeros((lanes,steps,63),dtype=torch.long)
    for i,(pos,blocks) in enumerate(eps):
        xy[i,:len(pos)]=torch.as_tensor(pos)
        labels[i,:len(pos)]=torch.as_tensor(blocks.reshape(-1,63).astype("int64"))
    xy,labels=xy.to(DEV),labels.to(DEV)
    g=torch.Generator(device=DEV).manual_seed(2772)
    off=torch.randint(0,420,(lanes,2),device=DEV,generator=g)
    mem=HM.Memory(lanes,DIM,HM.NS,torch.float32,"spatial",symmetric=True)
    p_ref,w_ref=mem.P,mem.W
    p_alt,w_alt=p_ref,w_ref
    torch.manual_seed(28321)
    gate=torch.nn.Linear(HM.NS,1,device=DEV)
    tally=torch.zeros(3,dtype=torch.long,device=DEV)
    error=torch.zeros(2,dtype=torch.float64,device=DEV)
    failures=torch.zeros((),dtype=torch.int32,device=DEV)
    max_err=torch.zeros((),device=DEV)
    for begin in range(0,steps,256):
        loc,contents=xy[:,begin:begin+256],labels[:,begin:begin+256]
        count=loc.shape[1]
        r,c=loc[...,0,None]+HM.KR,loc[...,1,None]+HM.KC
        valid=(r>=0)&(r<64)&(c>=0)&(c<64)
        q=mem.hippo(HM.grid(r.clamp(0,63).flatten(1),c.clamp(0,63).flatten(1),off))
        q=q.reshape(lanes,count,63,DIM)*valid[...,None]
        priorities=torch.rand(lanes,count,63,device=DEV,generator=g).masked_fill(~valid,-1)
        ids=priorities.topk(2,dim=-1).indices
        have=valid.gather(2,ids)
        accept=have&(torch.arange(2,device=DEV)<torch.randint(0,3,(lanes,count,1),device=DEV,generator=g))
        h=(q.gather(2,ids[...,None].expand(-1,-1,-1,DIM))*accept[...,None]).transpose(0,1)
        y=(F.one_hot((contents.gather(2,ids)-1).clamp(0,HM.NS-1),HM.NS).float()*accept[...,None]).transpose(0,1)
        weights=F.softplus(gate(y)).squeeze(-1)+.01
        pred,u,res,info=chunk_prefix_reads(p_alt,w_alt,h,y,weights,q)
        p_alt,w_alt=consolidate(p_alt,u),w_alt+res.transpose(1,2)@u.transpose(1,2)
        failures|=info.amax()
        for t in range(count):
            a=q[:,t]@w_ref.transpose(1,2)
            b=pred[:,t]
            current=valid[:,t]
            error+=torch.stack((((a-b).square()*current[...,None]).sum(dtype=torch.float64),
                                (a.square()*current[...,None]).sum(dtype=torch.float64)))
            max_err=torch.maximum(max_err,(a-b).abs().amax())
            same=a.argmax(-1)==b.argmax(-1)
            away=a.topk(2,dim=-1).values.diff().abs().squeeze(-1)>1e-4
            tally+=torch.stack((current.sum(),(current&same).sum(),(current&~same&away).sum()))
            p_ref,w_ref,info=dense(p_ref,w_ref,h[t],y[t],weights[t])
            failures|=info.amax()
    n,agreement,nontrivial_diff=(int(v) for v in tally.tolist())
    result=dict(steps=steps,episodes=lanes,queries=n,argmax_agreement=agreement,
                disagreements_above_margin=nontrivial_diff,
                read_relative_rms=float((error[0]/error[1]).sqrt()),
                max_read_difference=float(max_err),non_spd=int(failures))
    assert result["non_spd"]==0 and result["read_relative_rms"]<.01,result
    print("REAL PREFIX",result,flush=True)
    (HERE/"real_chunk.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    torch.set_float32_matmul_precision("highest")
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("check","timing","train-cost","real","chunk-cost","real-chunk"))
    args=parser.parse_args()
    {"check":gradient_check,"timing":benchmark,"train-cost":train_cost,"real":real_trace,"real-chunk":real_chunk,"chunk-cost":lambda:train_cost(vectorized=True)}[args.mode]()
