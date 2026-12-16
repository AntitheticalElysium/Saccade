"""Evaluation-only selective patch of a distant reward. Replay identical sensory and action inputs.
Compare removal of one past +1 with removal of a different equally large +1 in the same episode."""

from .base import C, OUT, output, np, torch, save, write, measure


def queries(d, f):
    selected = []
    mask = f["old"] & ~f["recent"] & (f["act"] >= 7)
    for i, e in enumerate(f["ep"]):
        if not mask[i].any():
            continue
        o = int(f["offset"][i])
        # Only awards whose feedback preceded the very first observation of the 96-step study.
        p = d.starts[e]
        award = np.diff(d.l["s_ach"][p : p + o].astype(int), axis=0).sum(1)
        action = d.l["t_action"][d.offset[e] : d.offset[e] + o - 1]
        for a in np.unique(f["act"][i, mask[i]]):
            target = np.flatnonzero((action == a) & (award == 1))
            other = np.flatnonzero((action != a) & (award == 1))
            if not len(other) or len(target) != 1:
                continue
            u = int(target[0])
            v = int(other[np.argmin(abs(other - u))])
            slots = np.flatnonzero(mask[i] & (f["act"][i] == a))
            for j in slots:
                selected.append((i, e, o + 95 + j, j, a, u + 1, v + 1))
    return np.asarray(sorted(selected, key=lambda x: x[2]))


@torch.no_grad()
def main():
    d = C.Data()
    f = np.load(OUT / "factual.npz")
    m, _, _ = C.make()
    b = m.belief
    samples = queries(d, f)
    print(len(samples), len(np.unique(samples[:, 1])), flush=True)
    groups = []
    for start in range(0, len(samples), 8):
        unit = samples[start : start + 8]
        i, ep, t, j, a, target, other = unit.T
        n = len(unit)
        total = t.max() + 1
        name = f"credit{start:03d}"
        if (OUT / (name + ".npz")).exists():
            groups.append(dict(np.load(OUT / (name + ".npz"))))
            continue
        carry = [b.initial(n, C.CPU) for _ in range(3)]
        state = m.record.zero(n, C.CPU)
        counted = np.zeros((n, 2), int)
        for lo in range(0, total, 48):
            batch = []
            time = np.arange(lo, min(lo + 48, total))[None] + t[:, None] + 1 - total
            for lane, e in enumerate(ep):
                batch.append(
                    [
                        None if q < 0 else (int(e), lane + 1, int(q), *d.tape[d.starts[e] + q])
                        for q in time[lane]
                    ]
                )
            c = C.T.tensors(C.D.gather(d.ep, batch), C.CPU)
            obs = m.perception(c["frames"], c["fixation"])
            _, rs = m.record.scan(obs.p, c["first"], state)
            state = rs[:, -1].clone()
            embed = b.percept_embed(obs, rs)
            cuts = [0] + [int(z) for z in torch.where(c["first"].any(0))[0] if z > 0] + [len(time[0])]
            for k, q in enumerate([None, target, other]):
                reward = c["reward"].clone()
                if k:
                    msk = time == q[:, None]
                    counted[:, k - 1] += msk.sum(1)
                    reward[torch.from_numpy(msk)] -= 1.0
                tok = b.tokens(embed, reward, c["terminated"], c["action"])
                for left, right in zip(cuts, cuts[1:]):
                    if c["first"][:, left].any():
                        carry[k] = C.GR.reset_carry(carry[k], c["first"][:, left])
                    y, carry[k] = b(tok[:, 2 * left : 2 * right], carry[k])
                if lo + len(time[0]) == total:
                    if k == 0:
                        predictions = []
                    feat = m.outcome.features(y[:, -1], None)
                    dist = m.outcome.bin_logp(feat).exp()
                    predictions.append(dist[:, m.outcome.bin_value >= 0.5].sum(-1).numpy())
        assert (counted == 1).all()
        np.testing.assert_array_equal(c["action"][:, -1].numpy(), a)
        result = dict(unit=unit, est=np.stack(predictions, 1))
        save(name, **result)
        groups.append(result)
        if start % 40 == 0:
            output(start + n)
    z = C.combine(groups)
    np.testing.assert_array_equal(samples, z["unit"])
    i, ep, t, j, a, target, other = samples.T
    baseline, same, control = z["est"].T
    life = f["full"][i, j, 1]
    cut = f["short"][i, j, 1]
    results = dict(
        n=len(ep),
        games=len(set(ep)),
        lag=np.quantile(t - target, [0, 0.25, 0.5, 0.75, 1]),
        control_lag=np.quantile(t - other, [0, 0.25, 0.5, 0.75, 1]),
        max_error=float(abs(baseline - life).max()),
    )
    results.update(
        effect=measure(ep, same, y=control),
        same=measure(ep, same, y=baseline),
        other=measure(ep, control, y=baseline),
        short=measure(ep, cut, y=baseline),
        early=measure(ep, same, t - target >= 150, control),
    )
    results["by_action"] = {str(u): measure(ep, same, a == u, control) for u in np.unique(a)}
    save("distant", unit=samples, est=z["est"], short=cut, lifetime=life)
    print(results)
    write("distant", results)


if __name__ == "__main__":
    main()
