"""Break the causal associations in the prior-lives reader while preserving reward counts per life."""

from prior import P, R, sys, np, json, torch, memory, model, loader, Correction
from judge_memory import score
from outcomes import read


def prepare():
    meta = [read(g) for g in range(37, 41)]
    eps = np.concatenate([m["eps"] for m, v in meta])
    dmg = np.concatenate([v[:, -1] for m, v in meta])
    donor = {k: [] for k in ["same", "different"]}
    use = []
    rng = np.random.default_rng(4211)
    for i in range(96):
        ok = (eps == eps[i]) & (np.arange(96) != i)
        a = np.flatnonzero(ok & (dmg == dmg[i]))
        b = np.flatnonzero(ok & (dmg != dmg[i]))
        valid = len(a) > 0 and len(b) > 0
        use.append(valid)
        for tag, ids in [("same", a), ("different", b)]:
            donor[tag].append(rng.choice(ids) if valid else i)
    return np.asarray(use), {k: np.array(v) for k, v in donor.items()}


@torch.inference_mode()
def run():
    sys.path.insert(0, str(P / "20261220_aw1_campaign"))
    from net import DEV, setup, guard

    setup()
    use, donors = prepare()
    m = model("control", DEV).outcome
    H, Y, L, _ = loader(m, DEV)
    x, y, l = H[216:], Y[216:], L[216:]
    idx = np.broadcast_to(np.arange(y.size(1)), y.shape).copy()
    labs = l.cpu().numpy()
    rng = np.random.default_rng(23120)
    for i, row in enumerate(labs):
        for j in np.unique(row):
            active = np.flatnonzero(row == j)
            idx[i, active] = rng.permutation(active)
    assert np.array_equal(np.take_along_axis(labs, idx, 1), labs)
    perm = y.gather(1, torch.tensor(idx, device=DEV))
    results = {}
    for seed in (3231, 3232, 3233):
        guard()
        net = Correction().to(DEV).eval()
        net.load_state_dict(torch.load(R / "run" / f"address_{seed}.pt", weights_only=True, map_location=DEV))
        avg = net.query(net.n(H[:216, ::17].float())).softmax(-1).mean((0, 1))
        accum = {}
        for group in np.split(np.arange(96), 16):
            raw = x[group].float()
            h = net.n(raw)
            q = net.query(h).softmax(-1)
            for name in ["real", "permute", "fixed", "equal", "same", "different"]:
                gid = donors[name][group] if name in donors else group
                k = net.key(net.n(x[gid].float())).softmax(-1)
                target = perm[group] if name == "permute" else y[gid]
                ask = (
                    avg.expand_as(q)
                    if name == "fixed"
                    else (torch.ones_like(q) / q.shape[-1] if name == "equal" else q)
                )
                u = memory(ask, k, target, l[gid], "address")
                logits = m.reward(raw) + net.read(
                    torch.cat([h, 16 * ((u + 1e-9).sqrt() - np.sqrt(1.0e-9))], 2)
                )
                ll = logits.log_softmax(-1).gather(2, y[group][:, :, None])[:, :, 0]
                accum.setdefault(name, []).append(ll.cpu().numpy())
        for k, v in accum.items():
            results.setdefault(k, []).append(np.concatenate(v))
        ref = np.load(R / "run" / f"address_{seed}.npz")["intact"]
        np.testing.assert_allclose(results["real"][-1], ref, rtol=0, atol=5.0e-5)
    d = {k: np.stack(v) for k, v in results.items()}
    score({k: d["real"] - d[k] for k in ("equal", "fixed", "permute")}, "binding")
    rows = {}
    rg = np.random.default_rng(129)
    w = rg.multinomial(use.sum(), np.ones(use.sum()) / use.sum(), 10000)
    for k, j in [("real", "same"), ("real", "different"), ("same", "different")]:
        z = (d[k] - d[j])[:, use].mean((0, 2), dtype=float)
        rows[k + "-" + j] = [float(z.mean()), *np.quantile(w @ z / len(z), [0.0125, 0.9875]).tolist()]
    rows.update(
        n=int(use.sum()),
        recipient=np.flatnonzero(use).tolist(),
        same=donors["same"][use].tolist(),
        different=donors["different"][use].tolist(),
    )
    print(rows["real-same"], rows["same-different"], use.sum(), flush=True)
    (R / "world_swap.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    run()
