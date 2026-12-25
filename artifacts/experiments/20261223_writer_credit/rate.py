"""Which learning rate, on which of the memory's weights, and can the run see an effect? (PLAN.md, 4) AP1.5's real memory (addressed read, optimizer moments),
through its own upper Mamba layers and outcome heads, trained by the trainer's outcome losses on the run's own 1,250 chunks (its streams, from the
checkpoint; uniform looks). Everything else is frozen, so what lies below the memory is computed once. Judged on MONITOR worlds and games, never DEV.
    python rate.py states        # GPU -> OUT/rate-*.npy, rate-monitor.pt
    python rate.py fits          # GPU -> rate.json"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.getcwd())
from saccade import data as D, model as M, train as T
from saccade.eval import memory as E

from credit import Past, WRITER

HERE, OUT, dev = Path(__file__).parent, Path.home() / ".cache/saccade_runs/20261223_writer_credit", torch.device("cuda")
R = yaml.safe_load((HERE / "config.yaml").read_text())
N, S, B, P, W = 1250, 256, 16, 8, 256
VALUE, ALL = ("value.",), ("",)                                          # the value path: its layer norm and projection
TRIES = [("near", ALL, 1e-5), ("far", ALL, 1e-5)] + [(c, w, r) for r in (3e-4, 1e-3) for w in (VALUE, ALL) for c in ("near", "far")]


def load():
    T.pin_kernels()
    ck = torch.load(R["start"], map_location="cpu", mmap=True, weights_only=False)
    model = M.M0(ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    return ck, ck["cfg"], model.requires_grad_(False)


def lower(model, x, carry, first):
    """The stream below the memory: x [B, 2 T, W] -> the association's input, and the carry of the layers under it."""
    seq, out = first.long().cumsum(1).repeat_interleave(2, 1), []
    for norm, mixer, c in zip(model.belief.norms[:3], model.belief.mixers[:3], carry):
        y, c = mixer(norm(x), c, seq, None)
        x = x + y
        out.append(c)
    return x, tuple(out)


def upper(model, x, carry, first, fresh):
    b, out = model.belief, []
    x, table = b.association(x, carry[-1], first, fresh)
    for norm, mixer, c in zip(b.norms[3:], b.mixers[3:], carry):
        y, c = mixer(norm(x), c, first.long().cumsum(1).repeat_interleave(2, 1), None)
        x = x + y
        out.append(c)
    return b.final_norm(x), (*out, table)


@torch.no_grad()
def states():
    OUT.mkdir(parents=True, exist_ok=True)
    ck, cfg, model = load()
    split = D.load_split(cfg)
    streams = D.Streams(split["train"], B, P, seed=ck["world_seed"], sensor=cfg["memory"]["sensor"], corpora=cfg["data"]["corpora"])
    streams.load_state(ck["streams"])
    X = np.lib.format.open_memmap(OUT / "rate-x.npy", "w+", np.float16, (N, B, S, 3, W))      # percept state, command state, percept embedding
    carry = [type(c)(*(getattr(c, f.name).to(dev) for f in M.fields(c))) for c in ck["carry"][:3]]
    record, rows, tic = ck["record"].to(dev), {k: [] for k in ("first", "valid", "reward", "terminated", "fresh")}, time.time()
    with T.autocast(dev, cfg):
        for u in range(N):
            c = streams.next(S)
            for k in ("first", "valid", "reward", "terminated"):
                rows[k].append(c[k])
            rows["fresh"].append(c["first"][:, P:] & (c["world"][:, P:] != c["world"][:, P - 1:-1]))
            for g in np.array_split(np.arange(B), 4):
                t = T.tensors({k: v[g][:, P:] for k, v in c.items()}, dev)
                Pc = model.perception(t["frames"], t["fixation"])
                _, after = model.record.scan(Pc.p, t["first"], record[g])
                record[g] = after[:, -1].clone()
                emb = model.belief.percept_embed(Pc, after)
                x, new = lower(model, model.belief.tokens(emb, t["reward"], t["terminated"], t["action"]), M.carry_rows(carry, g), t["first"])
                M.carry_put(carry, g, new)
                X[u, g] = torch.cat([x.unflatten(1, (S, 2)), emb[:, :, None].to(x.dtype)], 2).to(torch.float16).cpu().numpy()
            if u % 100 == 0:
                print(u, round(time.time() - tic), flush=True)
        X.flush()
        np.savez(OUT / "rate-rows.npz", **{k: np.stack(v) for k, v in rows.items()})
        out = []
        for ids in D.worlds(split["monitor"]):                           # the held-out worlds and games
            w = E.encode(model, cfg, [split["monitor"][i] for i in ids])
            x, _ = lower(model, w["x"], model.belief.initial(1, dev), w["c"]["first"])
            out.append({"x": x.half().cpu(), "world": bool(split["monitor"][ids[0]].world), **{k: w["c"][k].cpu() for k in ("first", "reward", "terminated", "episode")}, "fresh": w["fresh"].cpu()})
        torch.save(out, OUT / "rate-monitor.pt")
    print("states", len(out), round(time.time() - tic))


def losses(model, b_pred, emb, c):
    """G3 and G4 as p1_losses writes them. b_pred [B, P + S, W]; c: the chunk's rows, prefix included."""
    o, first, L = model.outcome, c["first"], P + S
    nf = ~first[:, P:] & c["valid"][:, P:]
    r, alive = c["reward"][:, P:][nf], (~c["terminated"][:, P:][nf]).float()
    end = lambda h: F.binary_cross_entropy_with_logits(o.cont_logit(h, r).float(), alive)
    h, ha = o.features(b_pred[:, P:], emb)[nf], o.features(b_pred, None)
    seg, ahead = first.long().cumsum(1), []
    for d in range(2, len(o.ahead) + 2):
        s = slice(P - d + 1, L - d + 1)
        ok = nf & (seg[:, P:] == seg[:, s]) & ~first[:, s] & c["valid"][:, s]
        ahead.append(-o.ahead_logp(ha[:, s][ok], c["reward"][:, P:][ok], d).mean() if ok.any() else ha.sum() * 0)
    hf = ha[:, P:][nf]
    return -o.reward_logp(h, r).mean() + end(h), -o.reward_logp(hf, r).mean() + sum(ahead) / len(ahead) + end(hf)


@torch.no_grad()
def judge(model, cfg, held):
    """Next-reward loss: each persistent world's late steps, each ordinary game's sum and length; the read on, and off on the worlds."""
    a, late, games = model.belief.association, [], []
    with T.autocast(dev, cfg):
        for w in held:
            c, scan, one = {k: v.to(dev) for k, v in w.items() if torch.is_tensor(v)}, a.scan, []
            for off in (False, True) if w["world"] else (False,):
                if off:
                    a.scan = lambda *z: (lambda t, k: (torch.zeros_like(t), k))(*scan(*z))
                y, _ = upper(model, c["x"].to(torch.bfloat16), model.belief.initial(1, dev)[3:], c["first"], c["fresh"])
                a.scan = scan
                bp = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1) * (~c["first"])[..., None]
                one.append(-model.outcome.reward_logp(model.outcome.features(bp, None), c["reward"])[0].float()[~c["first"][0]])
            if w["world"]:
                late.append([float(z[1265:2481].mean()) for z in one])
            else:
                games.append([float(one[0].sum()), len(one[0])])
    return np.array(late), np.array(games)


def fits():
    ck, cfg, model = load()
    X, rows, held = np.load(OUT / "rate-x.npy", mmap_mode="r"), dict(np.load(OUT / "rate-rows.npz")), torch.load(OUT / "rate-monitor.pt")
    a, o, sigma = model.belief.association, cfg["optimizer"], model.harmoniser.log_sigma.exp()
    start = {k: v.clone() for k, v in a.state_dict().items()}
    norms = [json.loads(l)["grad_norm"] for l in Path(R["start"]).with_name("log.jsonl").read_text().splitlines() if '"grad_norm"' in l][-40:]
    clip = min(1., o["grad_clip"] / float(np.median(norms)))             # the whole model's clipping, at its usual size
    model.requires_grad_(True)
    opt0 = torch.optim.AdamW(model.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
    opt0.load_state_dict(ck["opt"])
    moments = {n: {k: v.clone() if torch.is_tensor(v) else v for k, v in opt0.state[p].items()} for n, p in a.named_parameters()}
    decay = {id(p): g["weight_decay"] for g in opt0.param_groups for p in g["params"]}
    model.requires_grad_(False), a.requires_grad_(True)
    late0, games0 = judge(model, cfg, held)
    res = {"AP1.5": {"late": late0[:, 0].mean(), "read off": late0[:, 1].mean(), "ordinary": games0[:, 0].sum() / games0[:, 1].sum()}, "clip": clip}
    print("AP1.5", res["AP1.5"], "clip", round(clip, 2), flush=True)
    draw, tic, kept = np.random.default_rng(0).integers(len(late0), size=(4000, len(late0))), time.time(), {}
    for credit, scope, rate in TRIES:
        a.load_state_dict(start)
        name = f"{credit}, {'value path' if scope == VALUE else 'whole memory'} at {rate:g}"
        opt = torch.optim.AdamW([{"params": [p], "weight_decay": decay[id(p)], "high": n.startswith(scope)} for n, p in a.named_parameters()], lr=1e-5, betas=tuple(o["betas"]), eps=o["eps"])
        for n, p in a.named_parameters():
            opt.state[p] = {k: v.clone() if torch.is_tensor(v) else v for k, v in moments[n].items()}
        carry = tuple(type(c)(*(getattr(c, f.name).to(dev).clone() for f in M.fields(c))) for c in ck["carry"][3:])
        cache, past, curve = ck["cache"].to(dev).clone(), Past(B, 2560 + S, W, a.lag, dev), []
        torch.manual_seed(0)
        for u in range(N):
            f = o["min_lr_ratio"] + (1 - o["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * u / N))
            for g in opt.param_groups:
                g["lr"] = max(rate * f, 1e-5) if g["high"] else 1e-5
            z = torch.from_numpy(X[u]).to(dev)
            c = {k: torch.from_numpy(v[u]).to(dev) for k, v in rows.items()}
            first, x = c["first"][:, P:], z[:, :, :2].flatten(1, 2)
            if credit == "far":
                for k in ("base", "pending", "key"):
                    getattr(carry[-1], k).requires_grad_()
            with T.autocast(dev, cfg):
                y, after = upper(model, x.to(torch.bfloat16), carry, first, c["fresh"])
                nxt = y[:, 1::2]
                pred = torch.cat([cache.to(nxt.dtype), nxt[:, :-1]], 1) * (~c["first"])[..., None]
                g3, g4 = losses(model, pred, z[:, :, 2].to(torch.bfloat16), c)
            opt.zero_grad(set_to_none=True)
            (clip * (g3 / sigma[2] + g4 / sigma[3])).backward()
            if credit == "far":
                past.teach(list(range(B)), a, *(getattr(carry[-1], k).grad for k in ("base", "pending", "key")))
                past.add(list(range(B)), x, first, c["fresh"], a, u)
            opt.step()
            cache = torch.cat([pred[:, -P:], nxt[:, -1:]], 1).detach().float()
            carry = tuple(type(k)(*(getattr(k, f.name).detach() for f in M.fields(k))) for k in after)
            if u + 1 in (125, 625, N):
                late, games = judge(model, cfg, held)
                moved = {q: float(torch.cat([(p - start[n]).flatten() for n, p in a.named_parameters() if n.startswith(q)]).norm() / torch.cat([start[n].flatten() for n in start if n.startswith(q)]).norm())
                         for q in ("key", "value", "query", "read")}
                d = 1000 * (late0[:, 0] - late[:, 0])
                curve.append({"update": u + 1, "saved, late": [float(d.mean()), *np.percentile(d[draw].mean(1), [2.5, 97.5]).tolist()], "the read gives": float(1000 * (late[:, 1] - late[:, 0]).mean()),
                              "ordinary, relative cost": float(games[:, 0].sum() / games0[:, 0].sum() - 1), "weights moved": moved})
                kept[credit, scope, rate, u + 1] = late[:, 0]
                q = curve[-1]
                print(f"{name:32s} {u + 1:5d}  saved {q['saved, late'][0]:+.2f} [{q['saved, late'][1]:+.2f}, {q['saved, late'][2]:+.2f}]  read gives {q['the read gives']:.2f}  ordinary {q['ordinary, relative cost']:+.1%}  moved",
                      {k: f"{v:.0%}" for k, v in moved.items()}, round(time.time() - tic), flush=True)
        res[name] = curve
        if credit == "far":
            for u in (125, 625, N):
                d = 1000 * (kept["near", scope, rate, u] - kept["far", scope, rate, u])
                res[f"{name}, against near, {u}"] = q = [float(d.mean()), *np.percentile(d[draw].mean(1), [2.5, 97.5]).tolist()]
                print(f"{'':10s}far against near, {u}: {q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]", flush=True)
        (HERE / "rate.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"states": states, "fits": fits}[sys.argv[1]]()
