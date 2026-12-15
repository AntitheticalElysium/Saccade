"""C's exact attention over two learned sequential historical observations."""
import argparse
import importlib
import inspect
import json
import os
from pathlib import Path
import textwrap
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

G = importlib.import_module("artifacts.experiments.20261127_cache_free.granularity")
RT = importlib.import_module("artifacts.experiments.20261127_cache_free.routed")
C, A, DEVICE = G.C, G.A, G.DEV
BASE = C.OUT / "reserved_control/latest.pt"
SOURCE = C.OUT
OUT = Path(__file__).resolve().parent / "run_clean"
N = C.N + 1
SEED = 281211
CAPTURE_BATCH = 4


def expose_native(model):
    """Expose C's actual projections and stack without modifying their numerical routes."""
    source = inspect.getsource(C.install)
    bias = "        score = den.mem_score(pin['facts'],pin['belief'])"
    assert source.count(bias) == 1
    source = source.replace(bias, """        score = (pin['age'].new_zeros(pin['age'].shape).float() if
                 getattr(den, 'capture_moments', False) else den.mem_score(pin['facts'],pin['belief']))""")
    old = "        E = Q.shape[-1]"
    assert source.count(old) == 1
    source = source.replace(old, """        if getattr(den, 'capture_moments', False):
            return Q, K, vv, nk, nv, valid
""" + old)
    old = "    den.forward, den.step, den.glimpse_step = forward, step, glimpse_step"
    assert source.count(old) == 1
    source = source.replace(old, old + "\n    den.read_native = read\n    den.stack_native = spatial_stack")
    scope = dict(vars(C))
    exec(compile(source, __file__, "exec"), scope)
    C.install = scope["install"]
    return C.load("c", BASE) if model else None


def archive_pin(mem, pin):
    """Recent rows first, then every valid earlier observation in causal index order."""
    lane, tq = pin["lane"][:, 0], pin["tq"][:, 0]
    length = max(int(tq.max()), 3)
    old = torch.arange(length - 2, device=DEVICE).expand(len(tq), -1)
    valid = (old < tq[:, None] - 2) & mem.wm[lane[:, None],old].any(-1)
    facts = pin["facts"].new_zeros(len(tq), length-2, pin["facts"].shape[-1])
    content, fth, tokok = RT.payload(mem, lane, old, valid)
    new = dict(pin)
    for field, value in (("content", content.float()), ("fth", fth), ("kok", tokok),
                         ("facts", facts), ("age", (tq[:, None]-old).clamp_min(0))):
        new[field] = torch.cat((pin[field][:, :, :2], value[:, None]), dim=2)
    return new, valid


def native_context_bias(den, mem, pin):
    """Reuse C's learned confidence with only percept, time and belief inputs.

    Leave every engineered coverage input absent. Compute the observed
    view-key and lighting inputs directly without evaluating coverage.
    """
    lane, t = pin["lane"][:, 0], pin["tq"][:, 0]
    f = max(int(t.max()),3)
    recent = t[:, None] - torch.arange(1, 3, device=DEVICE)[None]
    older = torch.arange(f-2, device=DEVICE).expand(len(t),-1)
    ids = torch.cat((recent, older), -1).clamp_min(0)
    ok = mem.wm[lane[:, None], ids].any(-1) & (ids < t[:, None])
    latest = (t-1).clamp_min(0)
    view = torch.einsum("bd,bfd->bf", mem.vkey[lane, latest], mem.vkey[lane[:,None],ids])
    age = C.PR.age_features((t[:,None] - ids).float(), ok)
    past_light = mem.light[lane[:, None], ids]
    recent_light = (mem.light[lane,latest] * (t>0)[:,None])[:,None].expand_as(past_light)
    write = 1/(1+mem.unc[lane[:,None],ids])
    dreamed = mem.dream[lane[:,None],ids].float()
    facts = torch.cat((view.new_zeros((*view.shape,5)), (view*(t>0)[:,None])[...,None],
                       age, past_light, recent_light, write[...,None], dreamed.new_zeros((*view.shape,1)),
                       dreamed[...,None]), -1)
    return den.mem_score((facts * ok[...,None])[:,None].float(), pin["belief"].float())[:,0]


def moments(q, k, v, nk, nv, valid):
    """Per-query log partition and conditional value of each observation, FP32 reductions."""
    q, k, v, valid = q[:, 0], k[:, 0], v[:, 0], valid[:, 0]
    logz, mean = [], []
    for off in range(0, k.shape[1], 96):
        ks, vs = k[:, off:off+96], v[:, off:off+96]
        visible = valid[:, off:off+96]
        logits = torch.einsum("bqhe,bfnhe->bqhfn", q, ks).float()
        logits = logits.masked_fill(~visible[:, None, None], -1e4)
        z = logits.logsumexp(-1)
        logz.append(z.masked_fill(~visible.any(-1)[:, None, None], -torch.inf))
        mean.append(torch.einsum("bqhfn,bfnhd->bqhfd", (logits-z[..., None]).exp().to(vs.dtype), vs))
    null = torch.einsum("bqhd,hd->bqh", q[..., :nk.shape[-1]], nk.to(q.dtype)).float()
    native_query = q[..., :nk.shape[-1]]
    key = (k[..., :nk.shape[-1]].float() * valid[..., None, None]).sum(2) / valid.sum(2).clamp_min(1)[..., None, None]
    return torch.cat(logz, -1), torch.cat(mean, -2), null, nv, native_query, key


class SequentialRead(nn.Module):
    """The next attention query depends on the actual prefix read."""
    def __init__(self, member, width, calibrate=False, gated=False):
        super().__init__()
        member = member.float()
        self.register_buffer("member", member, persistent=False)
        self.register_buffer("group_of_query", member.argmax(0), persistent=False)
        self.register_buffer("group_mean", member / member.sum(1, keepdim=True), persistent=False)
        self.query_delta = nn.Linear(2 * width, width, bias=False)
        nn.init.zeros_(self.query_delta.weight)
        self.read_query = nn.Linear(width, width, bias=False) if calibrate else None
        self.read_time = nn.Linear(7, 1) if calibrate else None
        self.read_gate = nn.Linear(3*width, C.W.RD["heads"]) if gated else None
        if gated:
            nn.init.zeros_(self.read_gate.weight)
            nn.init.zeros_(self.read_gate.bias)
        if calibrate:
            nn.init.zeros_(self.read_query.weight)
            nn.init.zeros_(self.read_time.weight)
            nn.init.zeros_(self.read_time.bias)

    def forward(self, b, random=None, return_picks=False):
        logz, values, null = b["logz"].float(), b["values"], b["null"].float()
        ok = b["eligible"][:, None].expand(-1, len(self.member), -1).clone()
        key_all = F.normalize(b["key"].float().flatten(2), dim=-1)
        query = F.normalize(b["query"].float().flatten(2), dim=-1)
        if self.read_query is not None:
            time = b["time"].to(logz.device).float().reshape(-1, 1)
            old_age = time - torch.arange(logz.shape[-1] - 2, device=logz.device)
            age = torch.cat((time.new_tensor((1., 2.)).expand(len(time), -1), old_age.clamp_min(0)), -1)
            log = torch.log1p(age)
            # Same relative-time basis as C's learned native time projection.
            features = torch.stack((log / 8, age.clamp_max(4) / 4, log.sin(),
                                    (2*log).sin(), (4*log).sin(), log.cos(), (2*log).cos()), -1)
            bias = torch.einsum("bqd,bfd->bqf", self.read_query(query), key_all)
            bias = bias + self.read_time(features).squeeze(-1)[:, None]
            logz = logz + bias[:, :, None]
        # A constant per-query shift keeps the exact attention ratios finite.
        shift = torch.maximum(logz.amax(-1), null).detach()
        mass = (logz - shift[..., None]).exp()
        null_mass = (null - shift).exp()
        part = mass[..., :2].sum(-1) + null_mass
        out = (mass[..., :2, None] * values[..., :2, :]).sum(-2) + null_mass[..., None] * b["null_v"].float()
        initial = out / part.clamp_min(1e-20)[..., None]
        recent_logz = logz[..., :2]
        # Include the finite null in this reduction. All recent slots may
        # be absent, in which case logsumexp(recent_logz) has NaN derivatives.
        prior = torch.cat((recent_logz.mean(2), null.mean(2)[..., None]), -1).logsumexp(-1)
        native = logz[..., 2:].mean(2)
        key = key_all[:, 2:]
        raw_query = query
        query = torch.einsum("gq,bqd->bgd", self.group_mean, query)
        moments = (mass[..., 2:, None].to(values.dtype) * values[..., 2:, :])
        picked = []
        for _ in range(2):
            context = F.normalize((out / part.clamp_min(1e-20)[..., None]).flatten(2), dim=-1)
            context = torch.einsum("gq,bqd->bgd", self.group_mean, context)
            delta = self.query_delta(torch.cat((query, context), -1))
            offset = torch.einsum("bgd,bfd->bgf", delta, key)
            # This is the native attention contribution of a candidate in the
            # current read. The learned query residual changes its score.
            logits = torch.einsum("gq,bqf->bgf", self.member, (native - prior[..., None]).sigmoid()) + offset
            logits = logits.masked_fill(~ok, -1e4)
            if random is not None:
                u = torch.rand(logits.shape, generator=random, device=logits.device).clamp(1e-7, 1-1e-7)
                logits = logits - .20 * (-u.log()).log()
            index = logits.argmax(-1)
            feasible = ok.gather(-1, index[..., None]).squeeze(-1)
            picked.append(torch.where(feasible, index, -1))
            hard = F.one_hot(index, ok.shape[-1]).to(logits.dtype) * feasible[..., None]
            if random is None:
                weights = hard
            else:
                p = (logits / .30).softmax(-1) * feasible[..., None]
                weights = hard + (p - p.detach())
            ok = ok & ~hard.bool()
            w = weights[:, self.group_of_query]
            part = part + torch.einsum("bqf,bqhf->bqh", w, mass[..., 2:])
            contribution = torch.einsum("bqf,bqhfd->bqhd", w.to(moments.dtype), moments)
            out = out + contribution.float()
            prior_next = native.gather(-1, index[:, self.group_of_query, None]).squeeze(-1)
            prior = torch.logaddexp(prior, prior_next.masked_fill(~feasible[:, self.group_of_query], -torch.inf))
        read = out / part.clamp_min(1e-20)[..., None]
        if self.read_gate is not None:
            states = torch.cat((raw_query, F.normalize(initial.flatten(2), dim=-1),
                                 F.normalize(read.flatten(2), dim=-1)), -1)
            gate = 2*self.read_gate(states).sigmoid()
            read = initial + gate[..., None] * (read-initial)
        return (read, torch.stack(picked, -1)) if return_picks else read


def native_predict(den, b, weighted_value):
    tok = b["tok"]
    read = den.mem_out(weighted_value.to(tok.dtype).flatten(2)[:, None]).to(tok.dtype)
    z = torch.cat((tok[:, :, :G.NQ] + read, tok[:, :, G.NQ:]), 2)
    return den.head(den.stack_native(z, b["cond"], b["ang"]), b["cond"])


def errors(den, b, o):
    parts = native_predict(den, b, o)
    eh = [(x.float()-y.float()).square() for x, y in zip(parts, b["target"])]
    total = sum(e.flatten(1).sum(-1) for e in eh)
    archive = (eh[0][:, 0].sum(-1)[:, den.mem_cells] * b["archive"]).sum(-1)
    return total * b["ramp"], archive * b["ramp"]


def transform(x, f):
    if isinstance(x, dict):
        return {k: transform(v, f) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return tuple(transform(v, f) for v in x)
    return f(x)


def capture(split, chunks, seed, metadata=False):
    """Capture target-only replay arrays. Archive ordering contains every eligible frame."""
    cold = C.load
    expose_native(False)
    stash = {}
    gen = {}

    def load(*a, **kw):
        m, cfg, p = cold(*a, **kw)
        stash.update(den=m.denoiser, cfg=cfg, member=G.groups("block",p))
        torch.save(stash["member"].cpu(), OUT / "member.pt")
        return m, cfg, p
    C.load = load
    old_pin = C.extend_pin

    def extend():
        old_pin()
        empty = C.FR.empty_pin
        def augmented(shape, *a, **kw):
            d = empty(shape, *a, **kw)
            for k in ("lane", "tq", "generation"):
                d[k] = torch.zeros(shape, dtype=torch.long, device=DEVICE)
            return d
        C.FR.empty_pin = augmented
    C.extend_pin = extend
    original_fetch = A.fixed_fetch

    def fetch(mem, *a, **kw):
        stash["mem"] = mem
        old_reset, old = mem.reset, original_fetch(mem, *a, **kw)

        def reset(lanes):
            for lane in lanes:
                lane = int(lane)
                gen[lane] = gen.get(lane, 0) + 1
            return old_reset(lanes)

        def wrapped(score, b, t, *a, **kw):
            d = old(score, b, t, *a, **kw)
            d.update(lane=b, tq=t, generation=torch.tensor([gen.get(i, 0) for i in b.tolist()], device=DEVICE))
            return d
        mem.reset = reset
        return wrapped

    path = OUT / (f"{split}_{seed}" + ("_context" if metadata else ""))
    path.mkdir(exist_ok=True)
    index, start = [], time.monotonic()

    @torch.no_grad()
    def collect(xw, noise, s, pin, aux, eps, times, archive, request_filter):
        n = len(eps)
        # One signal per training request, balanced over noise levels. Each DEV
        # request is scored at all four levels on the corresponding same archive.
        lane, counter = pin["lane"][:, -1], pin["generation"][:, -1]
        poolable = np.array([int(ctr) == gen.get(int(l), 0) for l, ctr in zip(lane.tolist(), counter.tolist())])
        select = poolable if split == "dev" else poolable & (((eps * 31 + times * 13) % 4) == s // 2)
        ids = torch.as_tensor(np.flatnonzero(select), device=DEVICE)
        den, cfg, mem = stash["den"], stash["cfg"], stash["mem"]
        for rows in ids.split(CAPTURE_BATCH):
            if not len(rows):
                continue
            cpu_rows = rows.cpu()
            pa, state, fx, ep, good, motion = aux
            last = lambda x: x[rows, -1:]
            target = tuple(map(last, xw))
            noised = tuple((1 - s / den.k_max) * last(v) + s / den.k_max * u for v, u in zip(noise, target))
            cond = torch.full_like(last(pa), s)
            code = C.M.shortcut_code(cond, torch.full_like(cond, den.k_max.bit_length() - 1), den.k_max)
            pin1 = {k: last(v) for k, v in pin.items()}
            if metadata:
                data = {"ep": torch.from_numpy(eps[cpu_rows.numpy()].copy()),
                        "time": torch.from_numpy(times[cpu_rows.numpy()].copy()),
                        "level": torch.full((len(rows),),s,dtype=torch.int16),
                        "bias": native_context_bias(den,mem,pin1).half().cpu()}
                file = path / f"{len(index):05d}.pt"
                torch.save(data,file)
                index.append([file.name,len(rows),data["bias"].shape[-1]-2])
                continue
            whole, eligible = archive_pin(mem, pin1)
            den.place_input, den.motion_input = pin1, last(motion)
            with C.TR.autocast(DEVICE, cfg):
                tok, ang = C.M.Denoiser.embed(den, noised, tuple(map(last,state)), last(fx))
                z = den.conds((code, code), last(pa))
                idx = torch.cat((torch.arange(C.N, device=DEVICE).expand(len(rows),1,-1), C.M.window(last(fx)),
                                 torch.full((len(rows),1,1), C.LIGHT, device=DEVICE)), -1)
                rule = den.read_native(tok[:, :, :G.NQ], pin1, idx)
                old_tok = torch.cat((tok[:, :, :G.NQ]+rule, tok[:, :, G.NQ:]), 2)
                rule_out = den.head(den.stack_native(old_tok, z, ang), z)
                den.capture_moments = True
                try:
                    stats = moments(*den.read_native(tok[:, :, :G.NQ], whole, idx))
                finally:
                    den.capture_moments = False
            logz, values, null, null_v, query, key = stats
            ramp = cfg["edm"]["shortcut"]["ramp"][0] * s / den.k_max + cfg["edm"]["shortcut"]["ramp"][1]
            ar = archive[cpu_rows].to(DEVICE)
            error = [(x.float()-y.float()).square() for x,y in zip(rule_out, target)]
            old_loss = sum(e.flatten(1).sum(-1) for e in error)*ramp
            old_arch = (error[0][:,0].sum(-1)[:, den.mem_cells]*ar).sum(-1)*ramp
            b = dict(tok=tok, cond=z, ang=ang, target=target, archive=ar,
                     ramp=torch.full_like(old_loss,ramp), rule_full=old_loss, rule_arch=old_arch,
                     logz=logz.half(),values=values.half(),null=null,null_v=null_v[None,None],
                     query=query.half(),key=key.half(),eligible=eligible,
                     ep=torch.as_tensor(eps[cpu_rows.numpy()].copy()),time=torch.as_tensor(times[cpu_rows.numpy()].copy()),
                     level=torch.full((len(rows),), s, dtype=torch.int16))
            # Null value is a shared constant, not a per-example memory.
            b["null_v"] = b["null_v"].expand(len(rows), -1,-1,-1)
            file = path / f"{len(index):05d}.pt"
            torch.save(transform(b, lambda a: a.detach().cpu().contiguous()),file)
            index.append([file.name,len(rows),eligible.shape[-1]])
        return torch.zeros(n,C.N), torch.zeros(n), torch.zeros(n), None

    src = inspect.getsource(A.audit)
    if split == "train":
        src = src.replace("split['dev']", "split['train']").replace("size=48", "size=192")
        src = src.replace("PARTS=parts_from_dev", "PARTS=PR.label_positions")
    if split == "dev" and seed != 66211:
        before = "    episodes = [episodes[i] for i in np.random.default_rng(66211)"
        assert src.count(before) == 1
        src = src.replace(before, """    used = set(np.random.default_rng(66211).choice(len(episodes),size=48,replace=False))
    episodes = [e for i,e in enumerate(episodes) if i not in used]
""" + before)
    src = src.replace("for i in np.random.default_rng(66211)", f"for i in np.random.default_rng({seed})").replace("seed=66211", f"seed={seed}")
    src = src.replace("fixed_fetch=fixed_fetch", "fixed_fetch=record_fetch")
    src = src.replace("p,g,v,trace=forward(xw,noise,s,q,aux,mode,swap)",
                      "p,g,v,trace=collect(xw,noise,s,q,aux,eps,times,masks['archived_return'],BUDGET)")
    src = src.replace("    ns['summarise']=save", "    ns['summarise']=save\n    ns['collect']=collect")
    scope = dict(vars(A),collect=collect,record_fetch=fetch)
    exec(compile(src,__file__,"exec"),scope)
    scope["audit"]("c",BASE,f"capture_{path.name}",chunks=chunks,reserve=2,total=4)
    (path/"index.json").write_text(json.dumps(index))
    print("CAPTURED",split,seed,sum(x[1] for x in index), "rows",round(time.monotonic()-start,1),"seconds",flush=True)


def batch_stream(split, seed, perm=None, native_context=False):
    path=OUT/f"{split}_{seed}"
    index=json.loads((path/"index.json").read_text())
    rows=range(len(index)) if perm is None else perm.permutation(len(index))
    for row in rows:
        file,_,_=index[row]
        b = torch.load(path/file,map_location="cpu",mmap=True,weights_only=True)
        if native_context:
            bias = torch.load(Path(str(path)+"_context")/file,map_location="cpu",mmap=True,weights_only=True)
            for key in ("ep","time","level"):
                assert torch.equal(b[key].reshape(-1),bias[key]),key
            assert b["logz"].shape[-1] == bias["bias"].shape[-1]
        b = transform(b, lambda a:a.to(DEVICE))
        if native_context:
            b["logz"] = b["logz"].float() + bias["bias"].to(DEVICE).float()[:,None,None]
        yield b


@torch.no_grad()
def evaluate(policy, den, cfg, split, seed, native_context=False):
    metrics=[]
    for b in batch_stream(split,seed,native_context=native_context):
        with C.TR.autocast(DEVICE,cfg):
            full,old=errors(den,b,policy(b))
        metrics.append({k:v.float().cpu().numpy().reshape(-1) for k,v in dict(full=full,archive=old,ep=b["ep"],time=b["time"],
                                                                 level=b["level"],rule_full=b["rule_full"],rule_arch=b["rule_arch"]).items()})
    return {k:np.concatenate([m[k] for m in metrics]) for k in metrics[0]}


def report(data):
    episode,ix=np.unique(data["ep"],return_inverse=True)
    rng=np.random.default_rng(21128)
    draws=rng.integers(len(episode),size=(4000,len(episode)))
    out={"rows":len(ix),"episodes":len(episode)}
    for k,ref in (("full","rule_full"),("archive","rule_arch")):
        a,b=[np.bincount(ix,weights=data[n]) for n in (k,ref)]
        pct=100*(a-b).sum()/b.sum()
        samples=100*(a-b)[draws].sum(1)/b[draws].sum(1).clip(1e-9)
        out[k]=[round(float(x),4) for x in (pct,*np.quantile(samples,(.025,.975)))]
    return out


def training(updates,train_seed,dev_seed,seed,adapt=False,freeze_query=False,calibrate=False,native_context=False,gated=False):
    model,cfg,_=expose_native(True)
    den=model.denoiser
    for p in model.parameters():
        p.requires_grad_(False)
    member=torch.load(OUT/"member.pt",map_location=DEVICE,weights_only=True)
    policy=SequentialRead(member,den.mem_null.numel()//2,calibrate,gated).to(DEVICE)
    groups = []
    if not freeze_query:
        groups.append({"params": list(policy.query_delta.parameters()), "lr": 5e-4})
    else:
        policy.query_delta.requires_grad_(False)
    if calibrate:
        groups.append({"params": list(policy.read_query.parameters()) + list(policy.read_time.parameters()), "lr": 5e-4})
    if gated:
        groups.append({"params": list(policy.read_gate.parameters()), "lr": 1e-3})
    if adapt:
        projections, stack = [], []
        for name,p in den.named_parameters():
            if name.startswith("mem_out."):
                p.requires_grad_(True)
                projections.append(p)
            elif name.startswith(("blocks.", "final_", "out.")):
                p.requires_grad_(True)
                stack.append(p)
        groups.extend(({"params": projections, "lr": 1e-4}, {"params": stack, "lr": 2e-5}))
    assert groups
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    parameters = [p for group in groups for p in group["params"]]
    name = f"seed{seed}" + ("_calibrate" if calibrate else "_adapt" if adapt else "")
    if freeze_query:
        name += "_fixed"
    if native_context:
        name += "_context"
    if gated:
        name += "_gate"
    rng=np.random.default_rng(seed)
    random=torch.Generator(device=DEVICE).manual_seed(seed)
    start=time.monotonic()
    count=0
    while count < updates:
        for b in batch_stream("train",train_seed,rng,native_context):
            if count in ({768} if gated else {0, 768} if native_context else {768, 1536} if calibrate else {768} if adapt else {0,256,768,1536}):
                validate(policy,den,cfg,dev_seed,name,count,adapt,native_context)
            opt.zero_grad(set_to_none=True)
            with C.TR.autocast(DEVICE,cfg):
                full,_=errors(den,b,policy(b,random))
            loss=full.mean()/sum(z[0].numel() for z in b["target"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            opt.step()
            count+=1
            if count%64==0:
                print("FIT",count,float(loss.detach()),"query norm",float(policy.query_delta.weight.detach().norm()),
                      "seconds",round(time.monotonic()-start,1),flush=True)
            if count==updates:
                break
    validate(policy,den,cfg,dev_seed,name,count,adapt,native_context)


def validate(policy,den,cfg,dev_seed,name,count,save_world=False,native_context=False):
    data=evaluate(policy,den,cfg,"dev",dev_seed,native_context)
    label=f"{name}_update{count}_dev{dev_seed}"
    np.savez(OUT/f"{label}.npz",**data)
    checkpoint = {"policy": policy.state_dict(), "read": den.state_dict()} if save_world else policy.state_dict()
    torch.save(checkpoint,OUT/f"{name}_update{count}.pt")
    summary=report(data)
    (OUT/f"{label}.json").write_text(json.dumps(summary,indent=2))
    print("EVAL",label,summary,flush=True)


def clean_reference(dev_seed):
    """Hold the reference's exact choices fixed while removing its legacy frame bias."""
    assert dev_seed == 66211
    model,cfg,_ = expose_native(True)
    raw = np.load(SOURCE / "gran_entering.npz")
    candidates = {}
    for ep, t, age, valid in zip(raw["ep"], raw["time"], raw["ages"], raw["valid"]):
        key = (int(ep), int(t))
        value = tuple(np.where(valid[2:], t - age[2:], -1))
        if key in candidates:
            assert candidates[key] == value
        candidates[key] = value

    def rule_without_bias(b):
        choices = torch.as_tensor([candidates[(int(ep), int(t))] for ep,t in
                                   zip(b["ep"].reshape(-1).tolist(),b["time"].reshape(-1).tolist())], device=DEVICE)
        q,d = b["logz"].shape[1:3]
        raw = torch.cat((choices.new_tensor((0,1)).expand(len(choices),-1), choices+2), -1)
        valid = torch.cat((torch.ones_like(choices, dtype=torch.bool),choices>=0),-1)
        idx = raw.clamp(0, b["logz"].shape[-1]-1)[:,None,None].expand(-1,q,d,-1)
        logz = b["logz"].float().gather(-1,idx).masked_fill(~valid[:,None,None],-torch.inf)
        values = b["values"].float().gather(-2,idx[...,None].expand(*idx.shape, b["values"].shape[-1]))
        weight = torch.cat((logz,b["null"][...,None]),-1).softmax(-1)
        return (weight[...,:-1,None]*values).sum(-2)+weight[...,-1,None]*b["null_v"]

    data = evaluate(rule_without_bias,model.denoiser,cfg,"dev",dev_seed)
    np.savez(OUT/"clean_reference.npz", **data)
    summary = report(data)
    (OUT/"clean_reference.json").write_text(json.dumps(summary, indent=2))
    print("SAME-CHOICE CLEAN READ",summary,flush=True)


def confirm(path,dev_seed):
    model,cfg,_=expose_native(True)
    member=torch.load(OUT/"member.pt",map_location=DEVICE,weights_only=True)
    checkpoint=torch.load(OUT/path,map_location=DEVICE,weights_only=True)
    if "policy" in checkpoint:
        model.denoiser.load_state_dict(checkpoint["read"])
        checkpoint=checkpoint["policy"]
    policy=SequentialRead(member,model.denoiser.mem_null.numel()//2, "read_query.weight" in checkpoint,
                          "read_gate.weight" in checkpoint).to(DEVICE)
    policy.load_state_dict(checkpoint)
    a=evaluate(policy,model.denoiser,cfg,"dev",dev_seed,"_context_" in path)
    np.savez(OUT/f"{Path(path).stem}_confirm{dev_seed}.npz",**a)
    print("CONFIRM",path,report(a),flush=True)


if __name__=="__main__":
    assert os.environ.get("MAMBA_DETERMINISTIC")=="1"
    OUT.mkdir(exist_ok=True)
    C.OUT=OUT
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="mode",required=True)
    c=sub.add_parser("capture")
    c.add_argument("split",choices=("train","dev"))
    c.add_argument("chunks",type=int)
    c.add_argument("seed",type=int)
    c.add_argument("--metadata",action="store_true")
    t=sub.add_parser("train")
    t.add_argument("--updates",type=int,default=768)
    t.add_argument("--train-seed",type=int,default=118322)
    t.add_argument("--dev-seed",type=int,default=66211)
    t.add_argument("--seed",type=int,default=SEED)
    t.add_argument("--adapt",action="store_true")
    t.add_argument("--freeze-query",action="store_true")
    t.add_argument("--calibrate",action="store_true")
    t.add_argument("--native-context",action="store_true")
    t.add_argument("--gated",action="store_true")
    d=sub.add_parser("confirm");d.add_argument("path");d.add_argument("seed",type=int)
    sub.add_parser("clean-reference")
    args=parser.parse_args()
    if args.mode=="capture": capture(args.split,args.chunks,args.seed,args.metadata)
    elif args.mode=="train": training(args.updates,args.train_seed,args.dev_seed,args.seed,args.adapt,args.freeze_query,args.calibrate,args.native_context,args.gated)
    elif args.mode=="confirm": confirm(args.path,args.seed)
    else: clean_reference(66211)
