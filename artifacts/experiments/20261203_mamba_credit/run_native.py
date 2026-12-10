"""Matched continuation with the native CUDA recurrence. See PLAN.md."""
import argparse
import importlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
C = importlib.import_module("artifacts.experiments.20261203_predictive_eye.collect")
F = importlib.import_module("artifacts.experiments.20261203_predictive_eye.fit")
E, M, D, CH = C.E, C.M, C.D, C.C
BASE = Path(__file__).resolve().parent
OUT = BASE / "run"
DEV = torch.device("cuda")
ARMS = ("frozen", "open", "visual", "all")


def book(cfg, split):
    data = torch.load(C.OUT / f"{split}.pt", mmap=True, weights_only=True)
    eps, _, _, _, n = C.open_panel(cfg, split, 48 if split == "dev" else 96)
    assert [(e.shard, e.slot) for e in eps] == data["source"]
    rng = np.random.default_rng({"train": 120331, "dev": 120332}[split])
    windows = CH.CENTRES[rng.integers(49, size=(len(eps), n))].numpy()
    return data, eps, windows


def train_chunk(tape, rows):
    data, eps, windows = tape
    recs = []
    for i in rows:
        e, t, w = (int(data[k][i]) for k in ("ep", "ts", "win"))
        history = [(e, e+1, j, *windows[e, j]) for j in range(t-16, t+2)]
        history[-2] = (e, e+1, t, *CH.CENTRES[w].tolist())
        recs.append(history)
    return D.gather(eps, recs)


@torch.no_grad()
def prepare(model, raw, cfg, look_teacher):
    c = E.TR.tensors(raw, DEV)
    r0 = model.record.zero(len(c["first"]), DEV)
    with E.TR.autocast(DEV, cfg):
        obs = model.perception(c["frames"], c["fixation"])
        _, rst = model.record.scan(obs.p, c["first"], r0)
        em = model.belief.percept_embed(obs, rst)
        x = model.belief.tokens(em, c["reward"], c["terminated"], c["action"])
        y, cp = model.belief(x[:, :16], model.belief.initial(len(x), DEV))
        bp = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2]], 1).float()
        _, source_carry = model.belief(x[:, 16:32], cp)
    if not look_teacher:
        return c, obs, rst, source_carry, None
    xx, truth = CH.inputs(obs.p.float(), obs.v.float(), raw, 8, cfg["fixation"]["chooser"]["history"])
    ids = (xx[2]>=0).nonzero().flatten()
    xx = tuple(v[ids] for v in xx)
    chooser = look_teacher
    a, no = chooser(xx), chooser((xx[0], xx[1], torch.zeros_like(xx[2])))
    win = CH.WIN.to(DEV)
    teacher = CH.policy((a - no).square().sum(-1)[:, win].sum(-1),
                        (truth[ids] - a).square().sum(-1)[:, win].sum(-1), cfg["fixation"]["chooser"])
    return c, obs, rst, source_carry, (r0, cp, bp, (xx, teacher, ids))


def pair_step(model, cfg, data, obs, rst, carry, source, fix, rr):
    """At a single point, branch on a fine crop and its exact blurred mate."""
    with E.TR.autocast(DEV, cfg):
        crop = M.crop(data["frames"][rr, source], fix)
        g = E.fovea(model.perception, torch.cat([crop, E.blurred_crop(crop, model.perception.acuity)]))
        percept = M.Percept(obs.p[rr, source].repeat(2, 1, 1), g,
                           obs.v[rr, source].repeat(2, 1), fix.repeat(2, 1))
        x = model.belief.percept_embed(percept, rst[rr, source].repeat(2, 1, 1))
        inputs = model.belief.tokens(x[:, None],
            *(data[k][rr, source, None].repeat(2, 1) for k in ("reward", "terminated", "action")))
        y, _ = model.belief(inputs, E.doubled(M.carry_rows(carry, rr)))
    return g, x, y


def target_loss(model, cfg, c, obs, rst, carry):
    rr = torch.arange(len(c["frames"]), device=DEV)
    fix = c["fixation"][:, -2]
    _, _, y = pair_step(model, cfg, c, obs, rst, carry, -2, fix, rr)
    cells = M.window(fix).repeat(2, 1)
    with E.TR.autocast(DEV, cfg):
        mu = model.pixels.mean(model.tsp.predict(y[:, 1], obs.p[:, -1].repeat(2, 1, 1),
                                                obs.v[:, -1].repeat(2, 1), cells))
    target = M.cell_pixels(M.crop(c["frames"][:, -1], fix)).float()/127.5 - 1
    return (mu.float() - target.repeat(2, 1, 1)).square().mean()


def regular(model, cfg, raw, pack, idx, weights):
    r0, cp, bp, gaze = pack
    rng = np.random.default_rng(120335 + idx)
    bootstrap = np.zeros(len(raw["first"]), bool)
    bootstrap[rng.choice(len(bootstrap), max(1, round(.25*len(bootstrap))), replace=False)] = True
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(120336 + idx)
        terms, *_ = E.TR.p1_losses(model, raw, cp, bp, None, cfg, bootstrap, 20000,
                                  record=r0, gaze=gaze)
    return {k: weights[k]*l for k,l in E.TR.groups(terms).items()}


def get_model(arm):
    model, cfg, _ = E.load("start")
    model.requires_grad_(False).eval()
    model.tsp.tsp.requires_grad_(True)
    model.tsp.belief.requires_grad_(True)
    if arm != "frozen":
        model.belief.requires_grad_(True)
    saved = torch.load(E.ROOT / E.CFG["start"], map_location="cpu", mmap=True, weights_only=False)
    chooser = CH.Head(cfg["fixation"]["chooser"]["history"]).to(DEV).eval().requires_grad_(False)
    chooser.load_state_dict(saved["fixation_controller"]["head"])
    weights = {k: float(g) for k,g in zip(model.harmoniser.groups, model.harmoniser.log_sigma.neg().exp())}
    return model, cfg, chooser, weights


def gradients(model, target, regular_groups):
    items = [("pair", target), *regular_groups.items()]
    named = list(model.belief.named_parameters())
    vector = lambda gs, keys: torch.cat([g.reshape(-1).float()
        for (n, p), g in zip(named, gs) if g is not None and keys(n)])
    results = {}
    grads = {k: torch.autograd.grad(loss, [p for _,p in named], retain_graph=True, allow_unused=True)
             for k, loss in items}
    # Zero-pad gradients for parameters absent from a path before taking dot products.
    for k,g in grads.items():
        grads[k] = [torch.zeros_like(p) if a is None else a for (_, p),a in zip(named,g)]
    selections = {"belief":lambda n:True, "mixers":lambda n:n.startswith("mixers"),
                  "fine_fusion":lambda n:n.startswith("spatial_fusion")}
    for name, sel in selections.items():
        v = {k: vector(gs, sel) for k,gs in grads.items()}
        v["head_sum"] = v["G3"] + v["G4"] + v["G5"]
        v["visual_sum"] = v["G1"] + v["G2"]
        ref = v["pair"]
        dn = float(ref.square().sum())
        results[name] = {k: dict(norm=float(z.norm()), relative_norm=float(z.norm()/ref.norm()),
                                    cosine=float(torch.nn.functional.cosine_similarity(z,ref,dim=0)),
                                    projection=float(z.dot(ref)/dn)) for k,z in v.items()}
    return results


def fit(arm, tape, updates, batch, audit):
    model, cfg, teacher, weights = get_model(arm)
    tsp = list(model.tsp.tsp.parameters()) + list(model.tsp.belief.parameters())
    groups = [{"params": tsp, "lr":1.5e-4}]
    if arm != "frozen":
        groups.append({"params": list(model.belief.parameters()), "lr":1e-4})
    opt = torch.optim.AdamW(groups, weight_decay=.01)
    rng = np.random.default_rng(120334)
    records = []
    for idx in range(updates):
        raw = train_chunk(tape, rng.integers(len(tape[0]["ep"]), size=batch))
        measure = audit and idx < min(updates,8)
        active = arm in ("visual","all") or measure
        c, obs, rst, cs, p1 = prepare(model, raw, cfg, teacher if active else None)
        target = weights["G2"] * target_loss(model, cfg, c, obs, rst, cs)
        reg = regular(model, cfg, raw, p1, idx, weights) if active else {}
        if measure:
            records.append(gradients(model, target, reg))
        use = ("G1","G2") if arm=="visual" else tuple(reg) if arm=="all" else ()
        loss = target + sum(reg[k] for k in use)
        rate = min(1,(idx+1)/20) * (.1 + .9*(1+math.cos(math.pi*(idx+1)/updates))/2)
        for g, peak in zip(opt.param_groups, (1.5e-4, 1e-4)):
            g["lr"] = rate*peak
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],
                                             1.0, error_if_nonfinite=True)
        opt.step()
        if idx == 0 or (idx+1)%40==0 or idx+1==updates:
            print("train", arm, idx+1, "paired_loss",float(target), "gradient",float(grad),
                  "peak_GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)
    if records:
        (OUT/"gradients.json").write_text(json.dumps(dict(weights=weights, batches=records),indent=2)+"\n")
    return model, cfg


@torch.no_grad()
def evaluate(model, cfg, tape, name, capture=False):
    info, episodes, windows = tape
    n = len(info["ep"])
    scores = np.empty((n, 2, 81), np.float32)
    mse = np.empty_like(scores)
    signals = {}
    T = windows.shape[1]
    for b in range(0, len(episodes), 4):
        eids = np.arange(b, min(b+4,len(episodes)))
        raw = D.gather(episodes, [[(e,e+1,t,*windows[e,t]) for t in range(T)] for e in eids])
        c = E.TR.tensors(raw, DEV)
        with E.TR.autocast(DEV, cfg):
            obs = model.perception(c["frames"], c["fixation"])
            _, rst = model.record.scan(obs.p, c["first"], model.record.zero(len(eids), DEV))
            x = model.belief.tokens(model.belief.percept_embed(obs,rst), c["reward"], c["terminated"], c["action"])
            carry = model.belief.initial(len(eids),DEV)
            use = torch.where(torch.isin(info["ep"],torch.from_numpy(eids)))[0]
            mark = info["ts"][use]
            previous = 0
            for t in mark.unique(sorted=True).tolist():
                _,carry = model.belief(x[:,previous*2:t*2],carry)
                previous = t
                selected = use[mark==t]
                rr = (info["ep"][selected]-b).to(DEV)
                src_fix = CH.CENTRES[info["win"][selected]].to(DEV)
                g,emb,y = pair_step(model,cfg,c,obs,rst,carry,t,src_fix,rr)
                pix = C.full_pixels(c["frames"][rr,t+1]).repeat(2,1,1)
                cells = torch.arange(81,device=DEV).expand(len(y), -1)
                v = obs.v[rr,t+1].repeat(2,1)
                pred = model.tsp.predict(y[:,1],obs.p[rr,t+1].repeat(2,1,1),v,cells)
                mu,ls = model.pixels(pred,v,cells)
                log = M.pixel_nll(mu, ls, pix).mean(-1)
                sq = (mu.float() - (pix.float()/127.5-1)).square().mean(-1)
                scores[selected] = torch.stack(log.chunk(2),1).cpu().numpy()
                mse[selected] = torch.stack(sq.chunk(2),1).cpu().numpy()
                if capture:
                    values = {"g":g,"embed":emb,"corrected":y[:,0],"predicted":y[:,1]}
                    for key,z in values.items():
                        zz = torch.stack(z.float().chunk(2),1).cpu().numpy()
                        if key not in signals:
                            signals[key] = np.empty((n,*zz.shape[1:]), np.float32)
                        signals[key][selected] = zz
                    inputs = {"periphery":obs.p[rr,t].gather(1,M.window(src_fix)[...,None].expand(-1,-1,obs.p.shape[-1])),
                              "lighting":obs.v[rr,t]}
                    for key,z in inputs.items():
                        zz = z.float().cpu().numpy()
                        if key not in signals:
                            signals[key] = np.empty((n,*zz.shape[1:]),np.float32)
                        signals[key][selected] = zz
    np.savez(OUT/f"{name}.npz", nll=scores, mse=mse, **signals)
    if "occupied" in info:
        r = dict(nll=F.report(info,scores),mse=F.report(info,mse))
        (OUT/f"{name}.json").write_text(json.dumps(r,indent=2)+"\n")
        print("eval",name, "full",r["nll"]["uniform"]["b_minus_f"],
              "night",r["nll"]["night_creatures"]["b_minus_f"],flush=True)


def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model,cfg,_,_ = get_model("frozen")
    dev = book(cfg,"dev")
    train = book(cfg,"train")
    if args.smoke:
        model,cfg = fit("open",train,2,4,True)
        return
    if args.arm == "baseline":
        evaluate(model,cfg,dev,"baseline",True)
        evaluate(model,cfg,train,"baseline_train",True)
        return
    model,cfg = fit(args.arm,train,args.updates,args.batch,args.arm=="all")
    torch.save(dict(belief=model.belief.state_dict(),tsp=model.tsp.state_dict(),update=args.updates),
               OUT/f"{args.arm}.pt")
    evaluate(model,cfg,dev,args.arm,False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=(*ARMS,"baseline"))
    p.add_argument("--updates",type=int,default=320)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args(ARGS))
