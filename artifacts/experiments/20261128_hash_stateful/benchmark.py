"""Exact observation-space RLS with memory-conditioned write weights."""
import argparse
import importlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

M = importlib.import_module("artifacts.experiments.20261128_hash_selective.experiment")
DEV, HERE = M.DEV, Path(__file__).resolve().parent


def weight_of(gate, values, remembered):
    return F.softplus(gate(torch.cat((values, remembered), -1))).squeeze(-1) + .01


def reference(base, readout, keys, values, queries, gate, packed):
    """Deferred D-space covariance update from the previous benchmark."""
    pending = base[..., :0]
    reads, used_weights = [], []
    for t, (key, target) in enumerate(zip(keys, values)):
        reads.append(queries[:, t] @ readout.transpose(1, 2))
        remembered = key @ readout.transpose(1, 2)
        weight = weight_of(gate, target, remembered)
        used_weights.append(weight)
        pending, readout, _ = M.deferred(base, pending, readout, key, target, weight,
                                       (packed[0][t], packed[1][t]))
    with torch.no_grad():
        state = M.consolidate(base, pending.detach())
    return torch.stack(reads, 1), torch.stack(used_weights), state, readout.detach()


PAIR_SOLVE = None
PROJECT = None


def rank_two(cross, diag, values, recalled, head, bias):
    """Small fixed-size factorization, gate and triangular solves."""
    w = F.softplus(F.linear(torch.cat((values,recalled),-1),head,bias)).squeeze(-1)+.01
    iw = w.to(diag.dtype).reciprocal()
    l00 = (diag[:,0,0]+iw[:,0]).sqrt()
    l10 = (.5*(diag[:,0,1]+diag[:,1,0]))/l00
    l11 = (diag[:,1,1]+iw[:,1]-l10.square()).sqrt()
    lower = torch.stack((l00,torch.zeros_like(l00),l10,l11),-1).reshape(-1,2,2)
    d = (values-recalled).to(diag.dtype)
    u0 = d[:,0]/l00[:,None]
    u1 = (d[:,1]-l10[:,None]*u0)/l11[:,None]
    r = torch.stack((u0,u1),1)
    p0 = cross[...,0]/l00[:,None]
    p1 = (cross[...,1]-l10[:,None]*p0)/l11[:,None]
    return lower,torch.stack((p0,p1),-1),r,w


def enable_fused_pair():
    global PAIR_SOLVE
    PAIR_SOLVE=torch.compile(rank_two,fullgraph=True,dynamic=False,options={"triton.cudagraphs":False})


def enable_sparse_projection():
    global PROJECT
    shader = importlib.import_module("artifacts.experiments.20261128_hash_stateful.project_sparse")
    PROJECT = shader.project


def local_recurrence(gram, b, payload, gate, rank):
    """Read-then-write recursion within one tile of admitted observations."""
    lanes, size = payload.shape[:2]
    columns = gram[..., :0]
    residual = payload[:, :0].to(gram.dtype)
    used_weights = []
    for i in range(0, size, rank):
        j = i+rank
        previous = columns[:, i:j]
        remembered = b[:, i:j] + (previous @ residual).to(b.dtype)
        if PAIR_SOLVE is not None and rank == 2:
            # Keep the compiled kernel shape fixed for all steps in a tile.
            full_cross = gram[:, :, i:j] - columns @ previous.transpose(1,2)
            lower,tails,gain,w = PAIR_SOLVE(full_cross.contiguous(),full_cross[:,i:j].contiguous(),
                                           payload[:,i:j].contiguous(),remembered.contiguous(),
                                           gate.weight,gate.bias)
            tail = tails[:,j:]
        else:
            w = weight_of(gate, payload[:, i:j], remembered)
            cross = gram[:, i:, i:j] - columns[:, i:] @ previous.transpose(1, 2)
            small = M.symmetric(cross[:, :rank]) + torch.diag_embed(w.to(gram.dtype).reciprocal())
            lower, _ = torch.linalg.cholesky_ex(small, check_errors=False)
            tail = torch.linalg.solve_triangular(lower, cross[:, rank:].transpose(1, 2),
                                                upper=False).transpose(1, 2)
            gain = torch.linalg.solve_triangular(lower, (payload[:, i:j]-remembered).to(gram.dtype),
                                                upper=False)
        used_weights.append(w)
        new_column = torch.cat((gram.new_zeros(lanes, i, rank), lower, tail), 1)
        columns = torch.cat((columns, new_column), -1)
        residual = torch.cat((residual, gain), 1)
    return columns, residual, torch.stack(used_weights)


def compact(base, readout, keys, values, queries, gate, precision, tile_steps=None):
    """Extend the innovation factor on-policy, updating later rows tilewise."""
    steps, lanes, rank, width = keys.shape
    key = keys.transpose(0, 1).reshape(lanes, steps*rank, width)
    payload = values.transpose(0, 1).reshape(lanes, steps*rank, -1)
    b = key @ readout.transpose(1, 2)
    ph = PROJECT(base,key) if PROJECT is not None else base @ key.transpose(1, 2)
    math_dtype = torch.float64 if precision == "mixed" else ph.dtype
    gram = M.symmetric(key.to(math_dtype) @ ph.to(math_dtype))
    tile = (tile_steps or steps)*rank
    columns = gram[..., :0]
    residual = payload[:, :0].to(math_dtype)
    used_weights = []
    for i in range(0, steps*rank, tile):
        j = min(steps*rank,i+tile)
        previous = columns[:, i:j]
        tail_gram = gram[:,i:,i:j] - columns[:, i:] @ previous.transpose(1,2)
        current = b[:,i:j] + (previous @ residual).to(b.dtype)
        block,res,w = local_recurrence(tail_gram[:,:j-i], current, payload[:,i:j],gate,rank)
        tail = torch.linalg.solve_triangular(block,tail_gram[:,j-i:].transpose(1,2),
                                            upper=False).transpose(1,2)
        columns = torch.cat((columns,torch.cat((gram.new_zeros(lanes,i,j-i),block,tail),1)), -1)
        residual = torch.cat((residual,res),1)
        used_weights.append(w)
    u = torch.linalg.solve_triangular(columns, ph.transpose(1, 2).to(math_dtype),
                                     upper=False).transpose(1, 2).to(base.dtype)
    v = residual.to(payload.dtype)
    q = queries.flatten(1, 2)
    causal = torch.arange(steps, device=keys.device)
    causal = causal[:, None] > causal.repeat_interleave(rank)[None]
    read_delta = ((q @ u).reshape(lanes, steps, queries.shape[2], steps*rank)
                  .masked_fill(~causal[None, :, None], 0).flatten(1, 2) @ v)
    reads = (q @ readout.transpose(1, 2) + read_delta).view(lanes, steps, queries.shape[2], -1)
    with torch.no_grad():
        state = M.consolidate(base, u.detach())
        final_readout = readout + v.detach().transpose(1, 2) @ u.detach().transpose(1, 2)
    return reads, torch.cat(used_weights), state, final_readout


def fixture(lanes, steps, rank, width, value, dtype, changing):
    torch.manual_seed(331425)
    memory = M.HM.Memory(lanes, width, value, dtype, "spatial", symmetric=True)
    offset = torch.randint(0, 420, (lanes,2), device=DEV)
    row = torch.randint(0, 64, (lanes,steps*rank+63),device=DEV)
    col = torch.randint(0, 64, row.shape,device=DEV)
    features = memory.hippo(M.HM.grid(row,col,offset))
    queries = features[:,:63][:,None].expand(-1,steps,-1,-1)
    keys = features[:,63:].reshape(lanes,steps,rank,width).transpose(0,1).contiguous()
    if changing:
        # Real scaffold features from changing views, including repeated poses.
        pos = (torch.randint(-1, 2, (lanes,steps,2), device=DEV).cumsum(1)+32).clamp(5,58)
        r,c = pos[...,0,None]+M.HM.KR, pos[...,1,None]+M.HM.KC
        query_blocks = []
        for r_,c_ in zip(r.split(32,1), c.split(32,1)):
            query_blocks.append(memory.hippo(M.HM.grid(r_.flatten(1),c_.flatten(1),offset))
                                .reshape(lanes,-1,63,width))
        queries = torch.cat(query_blocks, 1)
        ids = torch.rand(lanes,steps,63,device=DEV).topk(rank,dim=-1).indices
        keys = queries.gather(2,ids[...,None].expand(-1,-1,-1,width)).transpose(0,1).contiguous()
    values = torch.randn(steps,lanes,rank,value,device=DEV,dtype=dtype).requires_grad_()
    gate = torch.nn.Linear(2*value,1,device=DEV,dtype=dtype)
    support = max(1,int(keys.count_nonzero(-1).max()))
    return (memory.P, memory.W, keys, values, queries, gate), M.pack(keys, support)


def compare(args, packed, precision, check_causal=True, tile_steps=None):
    def read(mode):
        x = args[3]
        for p in (*args[-1].parameters(), x):
            p.grad = None
        out = reference(*args, packed) if mode == "reference" else compact(*args, precision,tile_steps)
        out[0].square().mean().backward()
        gradients = tuple(p.grad.detach().clone() for p in (*args[-1].parameters(), x))
        return tuple(t.detach() for t in out) + gradients

    a,b = read("reference"),read("compact")
    legends = ("reads","weights","covariance","readout","gate_gradient","gate_bias_gradient","value_gradient")
    error = {name:float((x-y).norm()/x.norm().clamp_min(1e-15)) for name,x,y in zip(legends,a,b)}
    if check_causal:
        prefix = args[3].shape[0]//2
        changed = args[3].detach().clone()
        changed[prefix:] += 3.
        with torch.no_grad():
            q,w,*_ = compact(*args[:3],changed,*args[4:],precision,tile_steps)
        error["future_read_max"] = float((q[:,:prefix+1]-b[0][:,:prefix+1]).abs().max())
        error["future_weight_max"] = float((w[:prefix]-b[1][:prefix]).abs().max())
    assert all(torch.isfinite(x).all() for x in b),error
    return error


def time_shape(args, packed, precision, modes=("reference","compact"), tile_steps=None):
    timings={}
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for mode in modes:
            def run():
                for param in (*args[-1].parameters(),args[3]):
                    param.grad=None
                p,w,h,y,q,g = args
                out = reference(p,w,h,y,q,g,packed) if mode == "reference" else compact(p,w,h,y,q,g,precision,tile_steps)
                loss = out[0].square().mean()
                loss.backward()
                return tuple(t.detach() for t in (loss,*out[2:]))
            ref_out=run()
            ref_grad=tuple(p.grad.detach().clone() for p in (*args[-1].parameters(),args[3]))
            eager, eager_peak = M.device_time(run,warm=1,repeats=3)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                captured=run()
            graph.replay()
            stream.synchronize()
            for a,b in zip(ref_out,captured):
                torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
            for a,b in zip(ref_grad,(*args[-1].parameters(),args[3])):
                torch.testing.assert_close(a,b.grad,rtol=1e-5,atol=1e-6)
            repeat, _ = M.device_time(graph.replay,warm=2,repeats=5)
            count=args[2].shape[0]*args[2].shape[1]
            timings[mode] = dict(eager_ms=1000*eager/count,graph_ms=1000*repeat/count,
                                  eager_h=eager*M.FRAMES/(count*3600),
                                  graph_h=repeat*M.FRAMES/(count*3600),eager_peak_gib=eager_peak)
            del graph, captured, ref_out, ref_grad
            for param in (*args[-1].parameters(),args[3]):
                param.grad=None
    return timings


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("check","timing"))
    parser.add_argument("--precision",choices=("native","mixed"),default="native")
    parser.add_argument("--changing",action="store_true")
    parser.add_argument("--tile-steps",type=int)
    parser.add_argument("--compact-only",action="store_true")
    parser.add_argument("--fused-pair",action="store_true")
    opts=parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if opts.fused_pair:
        enable_fused_pair()
    rows=[]
    if opts.mode=="check":
        args,p=fixture(2,36,2,342,12,torch.float64,True)
        result=compare(args,p,"native",tile_steps=opts.tile_steps)
        assert max(result.values())<1e-8,result
        print("FP64",result,flush=True)
        rows.append(result)
    for lanes,steps in ((8,64),(2,256)):
        args,p=fixture(lanes,steps,2,M.DIM,98,torch.float32,opts.changing)
        parity=compare(args,p,opts.precision,tile_steps=opts.tile_steps)
        row=dict(lanes=lanes,steps=steps,precision=opts.precision,changing=opts.changing,tile_steps=opts.tile_steps,**parity)
        if opts.mode=="timing":
            assert max(parity[n] for n in ("reads","covariance","readout","gate_gradient","value_gradient")) < .005,parity
            modes = ("compact",) if opts.compact_only else ("reference","compact")
            row["times"]=time_shape(args,p,opts.precision,modes=modes,tile_steps=opts.tile_steps)
        rows.append(row)
        print(row,flush=True)
        del args,p
        torch.cuda.empty_cache()
    name=f"{opts.mode}_{opts.precision}_{'changing' if opts.changing else 'fixed'}"
    if opts.tile_steps:
        name += f"_tile{opts.tile_steps}"
    if opts.fused_pair:
        name += "_fused"
    (HERE/f"{name}.json").write_text(json.dumps(rows,indent=2)+"\n")
