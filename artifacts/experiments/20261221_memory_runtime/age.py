"""Frozen Phase 5 world. Vary only the score of a stored entry as a function of relative time."""

from common import *


def features(tag, t):
    # Relative distance features, t is a vector of lags.
    t = t.float().clamp_min(1)
    if tag == "log":
        return t.log()[:, None]
    if tag == "fields":
        x = torch.linspace(0, math.log(5000), 16, device=t.device)
        return torch.exp(-0.5 * ((t.log()[:, None] - x) / (1.15 * (x[1] - x[0]))).square())
    if tag == "phase":
        theta = t[:, None] * torch.logspace(
            math.log10(math.pi / 2), math.log10(2 * math.pi / 8192), 8, device=t.device
        )
        return torch.cat([theta.cos(), theta.sin()], 1) / math.sqrt(8)
    raise ValueError(tag)


def data(m, name):
    parts = []
    for g in range(28, 37) if name == "train" else range(4):
        for t in range(0, 24, 4):
            parts.append(dict(np.load(cache / f"{name}_{g}_{t}.npz")))
    n = 768 if name == "train" else 2112

    def take(k):
        x = [
            np.pad(
                d[k],
                [(0, 0), (0, n - d[k].shape[1])] + [(0, 0)] * (d[k].ndim - 2),
                mode="edge" if k != "valid" else "constant",
            )
            for d in parts
        ]
        return torch.from_numpy(np.concatenate(x, 0))

    d = NS(
        x=take("x"),
        life=take("live"),
        first=take("reset"),
        r=take("reward"),
        dead=take("dead"),
        valid=take("valid"),
        original=take("forecast").sum(2),
    )
    assert not (d.first & d.valid).any()
    return d


def param(tag):
    return nn.Parameter(torch.zeros((1, 1) if tag == "log" else (8, 16), device=dev))


def scan(m, d, tag, z=None, optimizer=None, seed=421, smoke=False):
    b = 8 if optimizer is not None else 4
    h = m.assoc
    n, L = d.life.shape
    block = 128
    table = features(tag, torch.arange(L, device=dev)) if tag in ["log", "fields", "phase"] else None
    picks = np.random.default_rng(seed).permutation(n) if optimizer is not None else np.arange(n)
    outputs = []
    diff = []
    for i in range(0, n if not smoke else b, b):
        ind = picks[i : i + b]
        L = int(np.nonzero(d.valid[ind].numpy())[1].max()) + 1 if optimizer is None else d.life.shape[1]
        x = d.x[ind, :L].to(dev).float()
        first = d.first[ind].to(dev)
        l = d.life[ind].to(dev)
        r = d.r[ind].to(dev)
        dead = d.dead[ind].to(dev)
        valid = d.valid[ind].to(dev)
        # Keep the original activation and matrix shapes for every written projection.
        kv = [h.write(xx[:, :, 0], xx[:, :, 1]) for xx in x.split(block, 1)]
        k, v = (torch.cat(items, 1) for items in zip(*kv))

        carry = m.belief.initial(b, dev)[3:]
        acc = []
        for t in range(0, L, block):
            e = min(t + block, L)
            sl = slice(t, e)
            mask, old, age = eligibility(l[:, :e], t)
            mask = mask & ~first[:, None, :e]
            hq = h.n(x[:, sl, 0])
            q = h.query(hq).softmax(-1)
            key = F.pad(k[:, : e - 1], (0, 0, 1, 0))
            weights = q @ key.transpose(1, 2)
            if tag == "native":
                weights = weights * (h.age * age.clamp_min(1).float().log()).exp()
            if table is not None:
                amp = q @ z if z.numel() > 1 else z.expand(b, e - t, 1)
                gain = (amp @ table[:e].T).gather(2, age.clamp_min(0).expand(b, -1, -1))
                weights = weights * gain.clamp(-12, 12).exp()
            weights = weights.masked_fill(~mask, 0.0)
            reply = (weights / weights.sum(2, keepdim=True).clamp_min(1.0e-10)) @ v[:, :e]
            delta = h.read(torch.cat([hq, 16 * ((reply + 1e-9).sqrt() - math.sqrt(1e-9))], 2))
            if smoke and tag == "native":
                ref = h(
                    x[:, sl, 0],
                    NS(rows=dict(key=k[:, :e], value=v[:, :e], first=first[:, :e], life=l[:, :e]), t=e),
                )
                assert torch.equal(delta, ref), (t, (delta - ref).abs().max())
            y = torch.stack([x[:, sl, 0] + delta, x[:, sl, 1]], 2).flatten(1, 2).bfloat16()
            seq = first[:, sl].long().cumsum(1).repeat_interleave(2, 1)
            nxt = []
            with T.autocast(dev, m.cfg):
                for a in range(3, 6):
                    ans, st = m.belief.mixers[a](m.belief.norms[a](y), carry[a - 3], seq)
                    y = y + ans
                    nxt.append(M.Mamba3Carry(*(getattr(st, f.name).detach() for f in fields(st))))
                out = m.belief.final_norm(y)[:, 1::2]
                feat = m.outcome.features(out.float(), None)
                rr = r.roll(-1, 1)[:, sl]
                alive = torch.where(dead.roll(-1, 1)[:, sl], -1.0, 1.0)
                value = m.outcome.reward_logp(feat, rr).float() + F.logsigmoid(
                    m.outcome.cont_logit(feat, rr).float() * alive
                )
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss = -value[valid.roll(-1, 1)[:, sl]].mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([z], 1.0, error_if_nonfinite=True)
                optimizer.step()
            acc.append(value.detach())
            carry = nxt
        scores = F.pad(torch.cat(acc, 1).roll(1, 1), (0, d.life.shape[1] - L)).cpu()
        if tag == "native":
            idx = d.valid[ind]
            u = (scores - d.original[ind]).abs()
            if float(u[idx].max()) > 1.0e-4:
                print(
                    "error",
                    i,
                    float(u[idx].max()),
                    float(u[idx].mean()),
                    int((u[idx] > 1.0e-5).sum()),
                    torch.nonzero((u > 1.0e-4) & idx)[:4],
                    flush=True,
                )
            diff.append(float(u[idx].max()))
        outputs.append(scores.numpy())
    if diff:
        print("tape check", max(diff), flush=True)
        if max(diff) > 1.0e-4:
            raise ValueError("forecast tape disagreement")
    return np.concatenate(outputs)


def run():
    start()
    m = panel.getarm("joint")
    print("age", float(m.assoc.age))
    train = data(m, "train")
    scan(m, train, "native", smoke=True)
    fits = {}
    for tag in ("log", "fields", "phase"):
        for seed in [102, 103, 104]:
            path = cache / f"time_{tag}_{seed}.npy"
            z = param(tag)
            if path.exists():
                z = nn.Parameter(gpu(np.load(path)))
            else:
                opt = torch.optim.AdamW([z], lr=0.003, weight_decay=0.0)
                tic = time.monotonic()
                for epoch in range(3):
                    y = scan(m, train, tag, z, opt, seed + epoch * 100)
                    print(
                        tag,
                        seed,
                        epoch,
                        round(-float(y.mean()), 6),
                        round(z.norm().item(), 5),
                        round(time.monotonic() - tic, 2),
                        flush=True,
                    )
                np.save(path, z.detach().cpu().numpy())
            fits[f"{tag}_{seed}"] = z.detach()
    save("time_fits", {k: v.cpu().numpy() for k, v in fits.items()})
    del train
    for name in ("main", "check0", "check1"):
        d = data(m, name)
        dest = cache / f"age_{name}.npz"
        if dest.exists():
            continue
        scores = {}
        for key in ["native", "none", *fits]:
            y = scan(m, d, key.split("_")[0], fits.get(key))
            scores[key] = y[d.valid.numpy()].reshape(4, 24, 2000)
            print(name, key, float(scores[key].mean()), flush=True)
        np.savez_compressed(dest, **scores)
    grade()


def grade():
    stats = {}
    raw = {}
    for split, names in [("main", ["main"]), ("repeat", ["check0", "check1"])]:
        files = [dict(np.load(cache / f"age_{name}.npz")) for name in names]
        vals = {k: np.concatenate([v[k] for v in files], axis=1).astype(float) for k in files[0]}
        for tag in ["log", "fields", "phase"]:
            vals[tag] = np.stack([vals[f"{tag}_{s}"] for s in (102, 103, 104)]).mean(0)
        data = {}
        for tag, ref in [
            ("none", "native"),
            ("log", "native"),
            ("fields", "native"),
            ("phase", "native"),
            ("fields", "log"),
            ("phase", "log"),
            ("fields", "phase"),
        ]:
            x = vals[tag] - vals[ref]
            label = tag + "-over-" + ref
            d = {}
            for group, rows in [
                ("all", x.mean((0, 2))),
                ("early", x[:, :, :768].mean((0, 2))),
                ("late", x[:, :, 768:].mean((0, 2))),
                *zip(["standard", "clocks", "damage", "both"], x.mean(2)),
            ]:
                d[group] = stat(rows)
                raw[f"{split}_{label}_{group}"] = rows
            data[label] = d
            print(split, label, d["all"])
        stats[split] = data
    save("time_scores", stats)
    np.savez_compressed(here / "time_scores.npz", **raw)


if __name__ == "__main__":
    if "grade" in sys.argv:
        grade()
    else:
        run()
