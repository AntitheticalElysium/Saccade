"""Direct spatial selection. No gradient to AP1. The learned dot product is the whole score."""

from net import (
    torch,
    ROOT,
    P,
    OLD,
    RUN,
    DEV,
    np,
    guard,
    setup,
    save,
    tensor,
    world,
    make_eye,
    cast,
    grad,
    count,
    M,
)
import gc, time, sys

SEEDS = (9217, 9218)


def arr(role, k):
    return torch.from_numpy(np.load(RUN / f"{role}_{k}.npy", mmap_mode="c"))


def raw(role, k):
    return np.load(OLD / f"cached_{role}/{k}.npy", mmap_mode="c")


def split(x):
    return [(x[:, j, 0], x[:, j, 1], None) for j in range(8)]


def prep(m, role):
    with torch.no_grad():
        p = tensor(arr(role, "prev"))
        c = m.denoiser.cond(torch.full_like(p, M.shortcut_code(7, 3, 8)), p)
    return arr(role, "x"), arr(role, "kv"), c


def trial(train, dev, name, seed):
    file = RUN / f"frozen_{name}{seed}.pt"
    if file.exists():
        return
    tic = time.monotonic()
    torch.manual_seed(seed + 73091)
    model = make_eye(name).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0002, weight_decay=0.05, fused=True)
    x, kv, cond = train
    y = tensor(np.stack([raw("train", "multi")[:, :, 0], raw("train", "visual")], -1)).float()
    selected = np.load(P / f"20261220_eye_decision/run/current{seed}.npz")
    ids = selected["order"]
    w = selected["crops"]
    ix = ids[:608]
    mu = tensor(x[ix]).float().mean((0, 1))
    sd = tensor(x[ix]).float().std((0, 1)).clamp_min(0.02)
    scale = (y[ix] - y[ix].mean(1, keepdim=True)).square().mean((0, 1)).sqrt().clamp_min(1e-5)

    def make(rows, loc=None):
        reach = tensor(rows)
        obs = (tensor(x[rows]).float() - mu) / sd
        val = y[reach]
        if loc is not None:
            i = torch.arange(len(rows), device=DEV)[:, None]
            obs = obs[i, loc]
            val = val[i, loc]
        return (
            obs,
            (val - val.mean(1, keepdim=True)) / scale,
            (tensor(kv[rows]).bfloat16() if name != "endpoint" else None),
            cond[reach],
        )

    fixed = make(ix)

    def group(batch, idx):
        x0, y0, k, c = batch
        return x0[idx], y0[idx], k[idx] if k is not None else None, c[idx]

    def loss(b, off):
        x0, y0, k, c = b
        # Match each site's own sampled window mean. Replay and new cardinalities differ.
        with torch.autocast("cuda", torch.bfloat16, enabled=name != "endpoint"):
            z = model(x0, None if k is None else split(k), c)
        y1 = (z[:, :off] - z[:, :off].mean(1, keepdim=True) - y0[:, :off]).square().mean()
        return y1

    trace = []
    for i in range(-1, 473):
        g = torch.Generator().manual_seed(seed if i < 0 else seed + i + 20000)
        if i >= 0:
            packet = make(ids[608 + 16 * i : 624 + 16 * i], tensor(w[i]))
        for j in range(700 if i < 0 else 4):
            opt.zero_grad(set_to_none=True)
            if i < 0:
                l = loss(group(fixed, tensor(torch.randint(608, (32,), generator=g))), 49)
            else:
                new = group(packet, tensor(torch.randint(16, (16,), generator=g)))
                old = group(fixed, tensor(torch.randint(608, (16,), generator=g)))
                # Independent scores in direct arms permit a joint forward over both groups.
                if name == "endpoint":
                    l = 0.5 * (loss(new, 4) + loss(old, 49))
                else:
                    xn, yn, kn, cn = new
                    xo, yo, ko, co = old
                    with cast():
                        z = model(
                            torch.cat([torch.nn.functional.pad(xn, (0, 0, 0, 45)), xo]),
                            split(torch.cat([kn, ko])),
                            torch.cat([cn, co]),
                        )
                    mse = lambda z, t: (z - z.mean(1, keepdim=True) - t).square().mean()
                    l = 0.5 * (mse(z[:16, :4], yn) + mse(z[16:], yo))
            l.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if (i == -1 and j in (5, 699)) or (i in (100, 250, 472) and j == 3):
                guard()
                gs = [grad(q.attn.qkv) for q in model.stream.layers] if name != "endpoint" else [grad(model)]
                assert min(gs) > 0
                trace.append(
                    dict(
                        packet=i,
                        loss=float(l.detach()),
                        grad=float(norm),
                        layer_grads=gs,
                        elapsed=time.monotonic() - tic,
                    )
                )
                print(
                    name,
                    seed,
                    i,
                    j,
                    round(trace[-1]["loss"], 4),
                    round(time.monotonic() - tic, 2),
                    flush=True,
                )
    del fixed, packet
    stats = dict(name=name, seed=seed, n=count(model), time=time.monotonic() - tic, trace=trace)
    save(f"frozen_{name}{seed}", stats)
    torch.save(dict(head=model.state_dict(), mean=mu, std=sd, scale=scale), file)
    del opt
    gc.collect()


@torch.no_grad()
def score(dev, name, seed):
    x, kv, c = dev
    filename = RUN / f"frozen_{name}{seed}.npz"
    if filename.exists():
        return
    a = torch.load(RUN / f"frozen_{name}{seed}.pt", weights_only=True, map_location=DEV)
    model = make_eye(name).to(DEV)
    model.load_state_dict(a["head"])
    model.eval()
    out = {}
    for policy in ["active", "wrong", "last"] if name == "direct" else ["active"]:
        scores = []
        for j in range(0, len(x), 64):
            part = slice(j, j + 64)
            inp = (tensor(x[part]).float() - a["mean"]) / a["std"]
            keys = None
            if name != "endpoint":
                keys = split(tensor(kv[part]).bfloat16())
                if policy == "wrong":
                    keys = keys[6::-1] + keys[-1:]
                if policy == "last":
                    keys = [keys[-1]] * 8
            with torch.autocast("cuda", torch.bfloat16, enabled=name != "endpoint"):
                scores.append(model(inp, keys, c[part]).float().cpu())
        out[policy] = torch.cat(scores).numpy()
    np.savez_compressed(filename, **out)
    print("scored", name, seed, flush=True)


def run():
    setup()
    m, _ = world()
    a, b = prep(m, "train"), prep(m, "dev")
    del m
    for seed in SEEDS:
        for arm in ("direct", "endpoint", "late"):
            guard()
            trial(a, b, arm, seed)
            score(b, arm, seed)
            gc.collect()


if __name__ == "__main__":
    run()
