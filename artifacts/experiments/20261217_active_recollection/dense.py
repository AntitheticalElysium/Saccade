"""Per-frame supervision of every aligned position when learning a goal-dependent fixation."""

from .core import RUN, torch, np, guard, save, write, log, time, C, load, se
from .orientation import Key, source, feats, world, align, CELLS, geo
from .present import test
from copy import deepcopy
from torch.nn import functional as F


def labels(role, lin):
    x = align(role)
    d = source(role)
    a = x["row"]
    delta = d["pos"][a + 1].numpy() - d["pos"][a].numpy()
    offset = geo["offset"]
    idx = np.zeros((17, 17), int) - 1
    idx[tuple((offset + 8).T)] = np.arange(len(offset))
    col = idx[tuple(np.moveaxis(offset[None] - delta[:, None] + 8, -1, 0))]
    q = d["p"][(a + 1)[:, None], CELLS[col.clip(min=0)]]
    np.testing.assert_array_equal(q[np.arange(len(a)), x["truth"]].numpy(), x["cue"])
    return {**feats(role, x, lin), "dense": q, "ok": torch.tensor(col >= 0)}


def logits(net, data, i, rng, mix):
    p, h, a, z, lag = [data[k][i].float() for k in ("x", "history", "address", "feature", "age")]
    p = 0.875 * p + 0.125 * torch.randn(p.shape, generator=rng)
    if net.arm == "recent":
        a = a * 0
        lag = lag * 0
        z = z * 0
    y = F.normalize(net.phi(torch.cat([p, h, a, z, lag], 2)), dim=2)
    q = data["dense"][i].float()
    valid = data["ok"][i]
    if mix:
        q = torch.cat([q, data["x"][i].float()], 1)
    u = F.normalize(net.cue(q), dim=2)
    raw = (u @ y.transpose(1, 2)) * net.logit.exp().clamp(max=100)
    loss = -raw[:, :62].log_softmax(2).diagonal(dim1=1, dim2=2)
    risk = (loss * valid).sum(1) / valid.sum(1)
    if mix:
        risk = (risk - raw[:, 62:].log_softmax(2).diagonal(dim1=1, dim2=2).mean(1)) / 2
    return risk


def learn(arm, seed, mix, tr, va):
    name = f"dense_{arm}_{seed}_{int(mix)}"
    p = RUN / (name + ".pt")
    torch.manual_seed(seed)
    net = Key(arm)
    if p.exists():
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["state"])
        return net.eval()
    tic = time.monotonic()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    rng = torch.Generator().manual_seed(seed + 3)
    lowest = np.inf
    hist = []
    for ep in range(10):
        net.train()
        for g in torch.randperm(len(tr["x"])).split(256):
            opt.zero_grad(set_to_none=True)
            loss = logits(net, tr, g, rng, mix).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            net.eval()
            gen = torch.Generator().manual_seed(366723)
            score = (
                torch.cat([logits(net, va, i, gen, mix) for i in torch.arange(len(va["x"])).split(256)])
                .mean()
                .item()
            )
        hist.append(score)
        if score < lowest:
            best = deepcopy(net.state_dict())
            at = ep
            lowest = score
        if ep - at >= 2:
            break
    torch.save(dict(state=best, at=at, hist=hist), p)
    net.load_state_dict(best)
    log(name, lowest, at, round(time.monotonic() - tic, 1))
    return net.eval()


def summarize(z, other, std, hard):
    hit = (C.WIN[:, :, None] == torch.tensor(CELLS)).any(1).numpy()
    yes = other["current"] == other["kind"][:, None]
    rows = {}
    for k, p in std.items():
        ok = (hit[p] & z["matching"][None]).any(2)
        prev = hard[k]
        correct = (hit[prev] & yes[None]).any(2)
        bad = ~correct & hit[prev, other["slot"]]
        rows[k] = [u.mean(0) for u in (ok, correct, bad)]
    out = {}
    for k in std:
        out[k] = {}
        for ref in ["original", "recent", "dense_recent"]:
            if ref not in rows:
                continue
            data = {}
            for name, f, ep, b in [
                ("ordinary", 0, z["ep"], z["ret"] == 0),
                ("unique", 0, z["ep"], (z["ret"] == 1) & (z["matching"].sum(1) == 1)),
                ("returns", 0, z["ep"], z["ret"] == 1),
                ("dark", 0, z["ep"], z["dark"] & (z["ret"] == 1)),
                ("conflict", 1, other["ep"], yes.sum(1) == 1),
                ("lure", 2, other["ep"], yes.sum(1) == 1),
            ]:
                data[name] = se(ep, rows[k][f], b, rows[ref][f])
            out[k][ref] = data
        log(k, [round(a["mean"], 4) for a in out[k]["original"].values()])
    write("dense", out)


def run():
    guard()
    m, _, _ = world("cpu")
    a = torch.eye(16)[..., None] * m.record.b
    lin = (torch.cat([a.real.flatten(1), a.imag.flatten(1)], 1) @ m.belief.record_in[0].weight.T).detach()
    tr, va = [labels(role, lin) for role in ("train", "valid")]
    z = load("orient")
    other = load("distractors")
    te = feats("dev", z, lin)
    hard = feats("dev", other, lin)
    std = {"original": z["all_0.875_full"], "recent": z["recent_0.875_full"]}
    acute = {"original": other["all_0.875"], "recent": other["recent_0.875"]}
    for name, arm, mix in [
        ("dense_all", "all", False),
        ("dense_recent", "recent", False),
        ("dense_both", "all", True),
    ]:
        models = [learn(arm, s, mix, tr, va) for s in [611, 612]]
        std[name] = np.concatenate([test(m, te, 731089, 1) for m in models])
        acute[name] = np.concatenate([test(m, hard, 33271, 6) for m in models])
        save("dense", **std, **{"hard_" + k: v for k, v in acute.items()})
    summarize(z, other, std, acute)


if __name__ == "__main__":
    run()
