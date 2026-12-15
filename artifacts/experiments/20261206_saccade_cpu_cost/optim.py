"""CPU experiments for reuse of invariant branches and causal history work."""
import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from saccade import chooser as C, data as D, gaze_credit as G, model as M, train as T
from artifacts.pacman_display.world import load_world

E = importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.measure")
HERE = Path(__file__).resolve().parent
CKPT = E.ROOT / "20261206_ap1_pacman_v3/run/world/ckpt_08.pt"


def local_window(den, length, episode, valid, device):
    t = torch.arange(length, device=device)
    ix = t[:, None] - torch.arange(den.window, -1, -1, device=device)
    idx = ix.clamp_min(0)
    ok = (ix >= 0) & (episode[:, :, None] == episode[:, idx]) & valid[:, idx]
    ok[..., -1] = True
    return (idx, ok), t.float()[:, None] * den.f_time


def prefill(den, history, code, pa, mem, fix):
    """KVs at absolute positions; omit frames outside the final cache's receptive field."""
    length = code.shape[1]
    width = den.window * sum(b.temporal for b in den.blocks)
    start = max(0, length - width)
    x = tuple(z[:, start:] for z in history)
    tok, space = den.embed(x, tuple(z[:, start:] for z in mem), fix[:, start:])
    cv = code[:, start:]
    conditions = den.conds(cv, pa[:, start:])
    valid = torch.ones_like(cv, dtype=torch.bool)
    win, _ = local_window(den, length - start, valid.long(), valid, cv.device)
    angle = torch.arange(start, length, device=cv.device).float()[:, None] * den.f_time
    angle = angle.expand(len(code), -1, -1)
    kv = []
    for block in den.blocks:
        if block.temporal:
            tok, new = block(tok, conditions, angle, win, None, den.phys)
            kv.append(tuple(z[:, -den.window:].contiguous() for z in new))
        else:
            tok = block(tok, conditions, space, None, None, den.phys)[0]
    return {"t": length, "kv": kv}


def physical(den, p, v, code, action, memory, cache):
    """Only the queries used by the coarse sampling stage; retain fine keys in real past."""
    belief, record = memory
    pt = den.inp[0](p) + den.pos + den.kind[0]
    pt = pt + den.record_read(record).to(pt.dtype)
    x = torch.cat((pt, (den.inp[2](v) + den.kind[2]).unsqueeze(-2), belief + den.kind[3]), -2)
    cells = torch.arange(M.N, device=p.device)
    space = torch.cat(((cells % M.GRID)[:, None] * den.f_space, (cells // M.GRID)[:, None] * den.f_space), -1)
    space = F.pad(space, (0, 0, 0, 1 + den.K)).expand(len(p), 1, -1, -1)
    angle = torch.full((len(p), 1, 1), float(cache["t"]), device=p.device) * den.f_time
    cond = den.cond(code, action)
    i = 0
    for block in den.blocks:
        if not block.temporal:
            x = block(x, cond, space)[0]
            continue
        sh, sc, gate, sh2, sc2, gate2 = block.mod(F.silu(cond)).unsqueeze(2).chunk(6, -1)
        q, k, val = block.attn.project(block.n1(x) * (1 + sc) + sh, angle[:, :, None].expand(-1, -1, x.shape[2], -1))
        past = cache["kv"][i]
        i += 1
        if past[0] is not None:
            if not block.past:
                past = tuple(z.index_select(-2, den.phys) for z in past)
            flatten = lambda z: z.permute(0, 2, 1, 3, 4).flatten(2, 3).unsqueeze(1)
            k, val = (torch.cat((flatten(old), now), dim=-2) for old, now in zip(past, (k, val)))
        x = x + gate * block.attn.attend(q, k, val)
        x = x + gate2 * block.mlp(block.n2(x) * (1 + sc2) + sh2)
    shift, scale = den.final_mod(F.silu(cond)).unsqueeze(2).chunk(2, -1)
    h = den.final_norm(x) * (1 + scale) + shift
    return den.out[0](h[:, :, :M.N]), den.out[2](h[:, :, M.N])


def branch(model, state, windows):
    n = windows.shape[1]
    rows = torch.arange(len(windows)).repeat_interleave(n)
    t = state["t"].repeat_interleave(n)
    data, obs = state["data"], state["obs"]
    focus = C.CENTRES[windows.flatten()]
    fine = model.perception.sharp(M.crop(data["frames"][rows, t], focus))
    token = model.belief.percept_embed(M.Percept(obs.p[rows, t], fine, obs.v[rows, t], focus), state["rs"][rows, t])
    stream = model.belief.tokens(token[:, None], *(data[name][rows, t, None] for name in ("reward", "terminated", "action")))
    y, _ = model.belief(stream, M.carry_rows(state["carry"], rows))
    b = y[:, 1:2]
    h = model.outcome.features(b[:, 0], None)
    actual = data["reward"][rows, t + 1]
    reward = model.outcome.reward_logp(h, actual)
    logit = model.outcome.cont_logit(h, actual).float()
    continuation = F.logsigmoid(torch.where(data["terminated"][rows, t + 1], -logit, logit))
    return fine.unflatten(0, windows.shape), b.unflatten(0, windows.shape), torch.stack((reward, continuation), -1).reshape(*windows.shape, 2)


def current_keys(den,glimpse,code,prev,fix,cache,kept):
    """Replay only the nine fine tokens and return their temporal K/V with shared physical rows."""
    cells=M.window(fix)
    x=den.inp[1](glimpse)+den.pos[cells]+den.kind[1]
    space=torch.cat(((cells%M.GRID)[...,None]*den.f_space,(cells//M.GRID)[...,None]*den.f_space),-1)
    angle=torch.full((len(x),1,1),float(cache["t"]),device=x.device)*den.f_time
    c=den.cond(code,prev)
    new=[]
    for block,physical_rows in zip(den.blocks,kept):
        if block.temporal:
            x,kv=block(x,c,angle,None,cache["kv"][len(new)],pkv=physical_rows)
            new.append(kv)
        else:
            x=block(x,c,space,pkv=physical_rows)[0]
    return new


def anchor_keys(model,cfg,state,window,fine):
    den=model.denoiser
    k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
    code=torch.full((len(window),1),M.shortcut_code(tc,k.bit_length()-1,k))
    fix=C.CENTRES[window[:,0],None]
    data=state["data"]
    p,eps,v=state["inputs"]
    kept=[]
    den.step((p,eps+(tc/k)*fine[:,:1],v),code,data["prev_action"][torch.arange(len(window)),state["t"],None],
             state["mem"],fix,state["cache"],keep=kept)
    return kept


def read_visual(model, cfg, state, window, probe, fine, belief, kept=None):
    n = window.shape[1]
    spread = lambda z: z.repeat_interleave(n, 0)
    r = torch.arange(len(window))
    row, time = spread(r), spread(state["t"])
    data, obs = state["data"], state["obs"]
    den = model.denoiser
    k, tc = den.k_max, cfg["edm"]["shortcut"]["context_signal"]
    pct = torch.full((len(row), 1), M.shortcut_code(tc, k.bit_length() - 1, k))
    fix = C.CENTRES[window.flatten(), None]
    p, eps, v = map(spread, state["inputs"])
    cache = G.subset_cache(state["cache"], r, spread)
    prev=data["prev_action"][row,time,None]
    glimpse=eps+(tc/k)*fine.flatten(0,1)[:,None]
    if kept is None:
        _,kv=den.step((p,glimpse,v),pct,prev,tuple(map(spread,state["mem"])),fix,cache)
    else:
        kv=current_keys(den,glimpse,pct,prev,fix,cache,[tuple(map(spread,pair)) for pair in kept])
    cache = den.commit(cache, kv)
    _, steps, _ = M.shortcut_ladder(cfg)
    q = torch.full_like(pct, M.shortcut_code(0, steps, k))
    target = C.CENTRES[probe]
    targetfix = spread(target)[:, None]
    out = den.step(tuple(map(spread, state["future"])), (pct, q), data["prev_action"][row, time+1, None],
                   (model.belief.memory(belief.flatten(0, 1)), state["ri"][row, time+1, None]), targetfix, cache)[0][1]
    light = obs.v[row, time+1]
    cells = M.window(targetfix[:, 0])
    truth = spread(M.cell_pixels(M.crop(data["frames"][r, state["t"]+1], target)))
    score = -M.pixel_nll(*model.pixels(model.tsp.reconstruct(out[:, 0], light, cells), light, cells), truth).mean((-1, -2))
    return score.reshape(window.shape)


def reuse_labels(model, cfg, state, windows, probe, batch=4, share_current=False):
    all_windows = torch.arange(49).expand(len(windows), -1)
    parts = [branch(model, state, w) for w in all_windows.split(batch, 1)]
    fine, belief, reward = (torch.cat(z, 1) for z in zip(*parts))
    r = torch.arange(len(windows))[:, None]
    kept=anchor_keys(model,cfg,state,windows,fine[r,windows]) if share_current else None
    visual = torch.cat([read_visual(model, cfg, state, w, probe, fine[r,w], belief[r,w], kept)
                        for w in windows.split(4, 1)], 1)
    return reward, visual


def baseline_labels(model, cfg, state, windows, probe):
    reward=E.reward_matrix(model,state,torch.arange(49).expand(len(windows),-1))
    visual=E.visuals(model,cfg,state,windows,probe,16541)[...,1]
    return reward,visual


def compare(functions, rounds=5):
    values = {key: fn() for key,fn in functions.items()}
    times = {key: [] for key in functions}
    names = list(functions)
    for i in range(rounds):
        for key in names[i%len(names):]+names[:i%len(names)]:
            start=perf_counter()
            functions[key]()
            times[key].append(1000*(perf_counter()-start))
    return values, {k:dict(median_ms=float(np.median(v)),raw_ms=v) for k,v in times.items()}


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,default=CKPT)
    args=parser.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(1853)
    model,cfg=load_world(args.checkpoint,torch.device("cpu"))
    den=model.denoiser
    sites=E.panel(cfg,"train",3)
    s=E.prepare(model,cfg,sites,16540)
    report={"checkpoint":str(args.checkpoint),"sha256":T.file_sha256(args.checkpoint),"threads":3}
    batch,count=3,256
    eps=torch.randint(0,4,(batch,count))
    valid=torch.rand(batch,count)>.15
    cand,times=compare({"reference":lambda:den._window(count,eps,valid,eps.device),
                        "local":lambda:local_window(den,count,eps,valid,eps.device)},60)
    assert torch.equal(cand["reference"][0][1],cand["local"][0][1])
    report["window"]=times
    print("window done",flush=True)
    for size in (4,49):
        windows=torch.stack([torch.randperm(49)[:size] for _ in sites])
        target=torch.arange(len(sites))+6
        vals,times=compare({"reference":lambda:baseline_labels(model,cfg,s,windows,target),
                            "reuse":lambda:reuse_labels(model,cfg,s,windows,target),
                            "reuse_batch_8":lambda:reuse_labels(model,cfg,s,windows,target,batch=8)},3)
        ref=vals["reference"]
        report[f"labels_{size}"]={"timing":times,"max_abs":{k:[float((x-y).abs().max()) for x,y in zip(ref,v)] for k,v in vals.items()}}
        for v in vals.values():
            torch.testing.assert_close(ref[0],v[0],rtol=1e-3,atol=.002)
            torch.testing.assert_close(ref[1],v[1],rtol=1e-3,atol=.002)
        print("labels",size,report[f"labels_{size}"],flush=True)
    t=E.PAST
    act=s["data"]["prev_action"][:,t:t+1]
    fix=s["obs"].fix[:,t:t+1]
    code=torch.full_like(act,M.shortcut_code(0,2,den.k_max))
    p,g,v=s["inputs"]
    for more in (False,True):
        old={"t":0,"kv":[(None,None) for _ in s["cache"]["kv"]]} if not more else s["cache"]
        def native():
            out=den.step((p,g,v),code,act,s["mem"],fix,old)[0]
            return out[0],out[2]
        cand,times=compare({"reference":native,"physical":lambda:physical(den,p,v,code,act,s["mem"],old)},12)
        for a,b in zip(*cand.values()): torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-5)
        report["physical_full" if more else "physical_empty"]={"timing":times,"max_abs":max(float((a-b).abs().max()) for a,b in zip(*cand.values()))}
    raw=s["history"]
    length=24
    x=tuple(z[:,:length] for z in raw)
    action=s["data"]["prev_action"][:,:length]
    look=s["obs"].fix[:,:length]
    code=torch.full_like(action,M.shortcut_code(cfg["edm"]["shortcut"]["context_signal"],den.k_max.bit_length()-1,den.k_max))
    memory=(s["mem"][0].expand(-1,length,-1,-1),s["ri"][:,:length])
    def stream():
        old=den.new_cache()
        for i in range(length):
            ti=slice(i,i+1)
            _,kv=den.step(tuple(z[:,ti] for z in x),code[:,ti],action[:,ti],tuple(z[:,ti] for z in memory),look[:,ti],old)
            old=den.commit(old,kv)
        return old
    vals,times=compare({"reference":stream,"prefill_tail":lambda:prefill(den,x,code,action,memory,look)},5)
    assert vals["reference"]["t"]==vals["prefill_tail"]["t"]
    diff=0.
    for old,new in zip(vals["reference"]["kv"],vals["prefill_tail"]["kv"]):
        for a,b in zip(old,new):
            diff=max(diff,float((a-b).abs().max()))
            torch.testing.assert_close(a,b,rtol=5e-5,atol=5e-5)
    report["prefill"]={"timing":times,"max_abs":diff,"frames":length}
    (HERE/"optim.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:{n:v["median_ms"] for n,v in x.get("timing",x).items()} for k,x in report.items()
                      if k in ("window","prefill","physical_empty","physical_full","labels_4","labels_49")}),flush=True)


if __name__ == "__main__":
    main()
