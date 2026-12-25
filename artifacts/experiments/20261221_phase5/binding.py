"""Post-hoc pairing tests on completed lives, with target-aligned donor observations."""

from panels import *
from importlib import import_module

fix = import_module("artifacts.experiments.20261221_phase5.replay").fix
from analyse import entry, w as weights


def mapping(x, ids):
    n = max(x)
    t = np.broadcast_to(np.arange(n), (4, n)).copy()
    switch = [t.copy() for _ in range(4)]
    for b, a in enumerate(ids):
        z = a.z
        prev = np.where(~z["first"])[0]
        assert len(prev) == 2000
        for l in np.unique(z["life"]):
            r = np.flatnonzero((z["life"] == l) & ~z["first"])
            assert len(r) > 0
            switch[0][b, r] = np.roll(r, 1)
            switch[1][b, r] = np.random.default_rng(427722 + b * 3000 + int(l) + a.j * 14000).permutation(r)
        for site, d in [(2, 2), (3, 1)]:
            donor = ids[b ^ d]
            other = np.where(~donor.z["first"])[0]
            switch[site][b, prev] = other
            assert (np.cumsum(~donor.z["first"])[other] == np.cumsum(~z["first"])[prev]).all()
    return [gpu(u) for u in switch]


@torch.no_grad()
def one(m, ids):
    d = history(m, ids)
    r = d.db.rows
    ps = r["percept"]
    ac = r["after_command"]
    b, n, _ = ps.shape
    rows = torch.arange(b, device=dev)[:, None]
    seq = r["first"]
    sh, perm, dam, clk = mapping([x.n for x in ids], ids)
    v = r["value"]
    keys = F.pad(r["key"][:, :-1], (0, 0, 1, 0))
    result = {}
    carry = {}
    reward = gpu(np.stack([np.pad(x.z["reward"], (0, n - x.n), mode="edge") for x in ids]))
    h = m.assoc
    metrics = []
    for start in range(0, n, 128):
        end = min(start + 128, n)
        sl = slice(start, end)
        mask, prior, age = eligibility(r["life"][:, :end], start)
        mask = mask & ~seq[:, None, :end]
        now = mask & ~prior
        old = mask & prior
        a = h.n(ps[:, sl])
        q = h.query(a).softmax(-1)
        factor = (h.age * age.clamp_min(1).float().log()).clamp(-20, 20).exp()
        key = keys[:, :end]
        val = v[:, :end]
        w = ((q @ key.transpose(1, 2)) * factor).masked_fill(~mask, 0)
        normalize = lambda x: x / x.sum(2, keepdim=True).clamp_min(1e-10)
        y = normalize(w) @ val
        flat = now * w + normalize(old.float()) * (old * w).sum(2, keepdim=True)
        ys = dict(
            on=y,
            cut=normalize(w * now) @ val,
            deny=y * 0,
            flat=normalize(((q * 0 + 0.125) @ key.transpose(1, 2)) * factor * mask) @ val,
            uniform_old=normalize(flat) @ val,
        )
        for nm, index in [("wrong", sh), ("permuted", perm)]:
            ys[nm] = y + (normalize(w) * prior) @ (v[rows, index[:, :end]] - val)
        for nm, flip, index in [("damage", 2, dam), ("clocks", 1, clk)]:
            donor = (rows ^ flip, index[:, :end])
            aff = q @ keys[donor].transpose(1, 2)
            mix = normalize(now * w + aff * factor * old)
            ys[nm] = (mix * now) @ val + (mix * old) @ v[donor]
        for nm, answer in ys.items():
            rep = 16 * ((answer.clamp_min(0) + 1e-9).sqrt() - math.sqrt(1e-9))
            delta = h.read(torch.cat([a, rep], 2))
            y1 = torch.stack([ps[:, sl] + delta, ac[:, sl]], 2).flatten(1, 2).to(torch.bfloat16)
            prev = carry.get(nm, m.belief.initial(b, dev)[3:])
            new = []
            f = seq[:, sl].long().cumsum(1).repeat_interleave(2, 1)
            with T.autocast(dev, m.cfg):
                for i in range(3, 6):
                    z, st = m.belief.mixers[i](m.belief.norms[i](y1), prev[i - 3], f)
                    y1 = y1 + z
                    new.append(st)
                prior_next = m.belief.final_norm(y1)[:, 1::2]
                l = m.outcome.features(prior_next.float(), None)
                r1 = reward.roll(-1, 1)[:, sl]
                score = m.outcome.reward_logp(l, r1).float() + F.logsigmoid(
                    m.outcome.cont_logit(l, r1).float()
                    * torch.where(r["terminal"].roll(-1, 1)[:, sl], -1.0, 1.0)
                )
            carry[nm] = new
            result.setdefault(nm, []).append(score)
    values = {k: torch.cat(t, 1).roll(1, 1)[d.valid].view(b, 2000) for k, t in result.items()}
    maxdiff = float((values["on"] - d.forecast.sum(-1)[d.valid].view(b, 2000)).abs().max())
    assert maxdiff < 1.0e-4, maxdiff
    for nm in ["wrong", "permuted", "damage", "clocks", "uniform_old", "cut"]:
        fl = (r["life"][d.valid] == 1).reshape(b, 2000)
        assert (values[nm][fl] - values["on"][fl]).abs().max() < 1.0e-5, nm
    return {k: z.cpu().numpy() for k, z in values.items()}


def report(arm, scores):
    results = {}
    groups = ["standard", "clocks", "damage", "both", "overall"]
    for key in scores:
        delta = (scores["on"].astype(float) - scores[key]).mean(2)
        if key == "on":
            delta = -scores[key].astype(float).mean(2)
        results[key] = {}
        for nm, a in zip(groups, [*delta, delta.mean(0)]):
            results[key][nm] = entry(a.mean(), weights @ a / 24)
        print(arm, key, results[key]["overall"], flush=True)
    (ROOT / f"bind_{arm}.json").write_text(json.dumps(results, indent=1) + "\n")
    np.savez_compressed(ROOT / f"bind_{arm}.npz", **scores)


def main():
    setup()
    fix()
    for arm in ["joint", "parent"]:
        m = getarm(arm)
        sample = []
        tic = time.monotonic()
        for j in range(24):
            ids = [lane(i, j) for i in range(4)]
            path = RUN / f"bind_{arm}{j}.npz"
            if not path.exists():
                trial = one(m, ids)
                np.savez_compressed(path, **trial)
            sample.append(dict(np.load(path)))
            if j % 4 == 0:
                print(arm, j, round(time.monotonic() - tic, 1), flush=True)
        report(arm, {k: np.stack([p[k] for p in sample], 1) for k in sample[0]})
        del m


if __name__ == "__main__":
    main()
