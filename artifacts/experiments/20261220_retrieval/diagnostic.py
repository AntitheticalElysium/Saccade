"""Capability only. No diagnostic fit used in the natural arms."""

from readers import (
    torch,
    nn,
    F,
    np,
    ROOT,
    RUN,
    query,
    Eye,
    Belief,
    Records,
    config,
    save,
    gpu_check,
    SEEDS,
)
import sys, gc, json, time
from types import SimpleNamespace as NS

ages = [6, 21, 37]


def jobs(mode):
    if mode == "ablate":
        return [(37, a) for a in ["mod", "clockmod", "normmod", "normclockbalance"]]
    if mode == "exposure":
        return [(37, a) for a in ["normclocklong", "normclockbias"]]
    if mode == "cross":
        return [
            (37, a)
            for a in [
                "base2",
                "base8",
                "normclock2",
                "normclock8",
                "normclocktimeonly",
                "normclockfocus",
                "normclockmod",
                "normclockfocusmod",
            ]
        ]
    if mode == "variable2":
        return [(0, a) for a in ["normclockmod", "normclocktimeonly"]]
    if mode == "base":
        return [(age, arm) for age in [37, 6, 21] for arm in ["base", "clock", "norm", "normclock", "supplied"]]
    if mode == "variable":
        return [(0, arm) for arm in ["base", "clock", "normclock", "supplied"]]
    if mode == "smoke":
        return [(37, q) for q in ["base", "normclock", "supplied"]]
    return [(37, q) for q in mode.split(",")]


def parity(d):
    torch.manual_seed(381)
    idx = torch.arange(11, device="cuda")
    x, p = d.inputs(idx)
    if d.eye:
        q = query.Ask(True).cuda()
        m = Eye("base").cuda()
        nn.init.normal_(q.send.weight, std=0.1)
        nn.init.normal_(q.head[-1].weight, std=0.1)
        m.load_state_dict(q.state_dict())
        query.DEV = "cpu"
        y, w = m(x, p, trace=True)
        u, a = q(x, p, trace=True)
        err = max((y - u).abs().max().item(), (w.sum(1) - a).abs().max().item())
        query.DEV = "cuda"
    else:
        m = Belief("base").cuda()
        nn.init.normal_(m.read.out.weight, std=0.1)
        k, v, age, ok = p
        p = (k.float(), v.float(), age, ok)
        _, _, res = m(x, p, trace=True)
        s = NS(key_in=k.float(), val_in=v.float(), mask=ok[:, None], earlier=ok[:, None], force=None)
        lhs, rhs = x.chunk(2, 1)
        y = m.read(lhs[:, None].repeat(1, 2, 1), rhs[:, None].repeat(1, 2, 1), s)
        err = float((res - y[:, 0]).abs().max().detach())
    assert err < 2e-5, err
    return err


def cases(d, age):
    rows = torch.arange(len(d.y), device="cuda")
    # Each dynamic request has both early and late alternatives, incl. an interior target.
    ix = rows[:, None].expand(-1, 3 if age == 0 else 1).flatten()
    cue = torch.arange(3, device="cuda").repeat(len(rows)) if age == 0 else torch.full_like(ix, ages.index(age))
    addr = torch.tensor([31, 16, 0], device="cuda")[cue]
    y = d.y[ix, addr]
    use = y != 4
    return ix[use], cue[use], addr[use], (y[use] > 4).float()


def score(m, d, c, ids, arm, mode="on"):
    r, cue, src, y = (z[ids] for z in c)
    x, p = d.inputs(r)
    if arm.endswith(("2", "8")):
        # Age 37 at the oldest, always include it. Retain original elapsed times.
        keep = torch.linspace(0, 31, int(arm[-1]), device="cuda").round().long()
        p = tuple(z[:, keep] for z in p)
    if arm == "supplied":
        at = (src + 16) % 32 if mode == "wrong" else src
        p = tuple(v[torch.arange(len(ids), device="cuda"), at][:, None] for v in p)
        if mode == "wrong":
            mode = "on"
    with torch.autocast("cuda", torch.bfloat16):
        result = m(x, p, mode, True, cue=cue)
    o, w = result[:2]
    if d.eye:
        s = o[:, :, 0].float().view(-1, 7, 7).mean(1)
        logit = s[:, -3:].mean(1) - s[:, :3].mean(1)
    else:
        logit = o.float()
    return logit, w, src


def report(m, d, c, arm):
    with torch.no_grad():
        m.eval()
        row, cue, src, y = c
        out = {}
        for mode in ["on", "wrong", "deny"]:
            scores = []
            weights = []
            for ix in torch.arange(len(y), device="cuda").split(128):
                a, w, _ = score(m, d, c, ix, arm, mode)
                scores.append(a)
                weights.append(w)
            score_all = torch.cat(scores)
            out[mode] = score_all.cpu().numpy()
            if mode == "on":
                w = torch.cat(weights)
                at = src if arm != "supplied" else torch.zeros_like(src)
                mass = w[torch.arange(len(y), device="cuda"), at]
                out.update(
                    mass=mass.cpu().numpy(), blank=(1 - w.sum(1)).cpu().numpy(), which=w.argmax(1).cpu().numpy()
                )
        out.update(episode=d.games[row.cpu().numpy()], label=y.cpu().numpy(), cue=cue.cpu().numpy())
    return out


def balanced(y, z):
    return float(((z[y > 0] > 0).mean() + (z[y == 0] <= 0).mean()) / 2)


def train(tr, te, age, arm, seed, smoke, step):
    torch.manual_seed(seed)
    m = (Eye if tr.eye else Belief)(arm, age == 0 or arm.endswith("bias")).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    ct, cv = cases(tr, age), cases(te, age)
    if arm.endswith(("long", "bias")):
        auxrun = torch.Generator().manual_seed(34123)
        length = len(cases(tr, 0)[0])
        ix = torch.cat([torch.randperm(len(ct[0]), generator=auxrun) for _ in range(4)])[:length].cuda()
        assert len(ix) == length
        ct = tuple(z[ix] for z in ct)
    y = ct[-1]
    weight = ((y == 0).sum() / y.sum()).view(1)
    norms = []
    for ep in range(1 if smoke else 12):
        m.train()
        order = torch.randperm(len(y)).cuda()
        for ids in (order[:192] if smoke else order).split(96):
            opt.zero_grad(set_to_none=True)
            z, w, src = score(m, tr, ct, ids, arm)
            loss = F.binary_cross_entropy_with_logits(z, y[ids], pos_weight=weight)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        norms.append([float(loss.detach()), float(gn)])
    out = report(m, te, cv, arm)
    if not smoke:
        np.savez_compressed(RUN / (step + ".npz"), **out)
    return dict(
        n=len(out["label"]),
        accuracy={k: balanced(out["label"], out[k]) for k in ["on", "wrong", "deny"]},
        mass=out["mass"].mean(0).tolist(),
        blank=out["blank"].mean(0).tolist(),
        mean_best=float(out["mass"].max(1).mean()),
        losses=norms,
    )


def main(which, mode):
    config()
    smoke = mode == "smoke"
    eye = which == "eye"
    tic = time.monotonic()
    tr, te = Records("train", eye), Records("dev", eye)
    print("loaded", which, round(time.monotonic() - tic, 2), flush=True)
    parity_error = parity(te)
    print("maximum error", parity_error)
    path = f"{which}_{mode}"
    res = (
        json.loads((ROOT / (path + ".json")).read_text())
        if (ROOT / (path + ".json")).exists() and not smoke
        else {}
    )
    for age, arm in jobs(mode):
        for seed in SEEDS[:1] if smoke else SEEDS:
            key = f"{which}_{age}_{arm}_{seed}"
            if key in res:
                continue
            gpu_check()
            row = train(tr, te, age, arm, seed, smoke, key)
            res[key] = dict(seed=seed, age=age, arm=arm, reference=parity_error, **row)
            print(
                key,
                *[round(v, 3) for v in row["accuracy"].values()],
                round(row["mean_best"], 3),
                round(time.monotonic() - tic, 1),
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
            if not smoke:
                save(path, res)


if __name__ == "__main__":
    for item in sys.argv[1:]:
        main(*item.split(":"))
        gc.collect()
        torch.cuda.empty_cache()
