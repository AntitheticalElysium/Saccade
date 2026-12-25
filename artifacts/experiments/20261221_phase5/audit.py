"""Slow independent chronology and read checks. No accelerator needed."""

from store import *


def checkseg(soft):
    g = torch.Generator().manual_seed(53782)
    n = torch.tensor([0, 1, 7, 31, 1300, 6, 0, 18])
    cols = torch.repeat_interleave(torch.arange(len(n)), n)
    idx = torch.randint(0, 1024, (len(cols),), generator=g)
    q, miss, k, v, c = [
        torch.randn(s, generator=g, requires_grad=True)
        for s in [(len(n), 64), (len(n), 4), (1024, 64), (1024, 16), (len(cols), 64)]
    ]
    trial = segment(q, miss, k, v, c, idx, cols, None, n.cumsum(0), soft)
    ref = []
    for i in range(len(n)):
        m = cols == i
        z = (q[i] * (k[idx[m]] + c[m])).double().reshape(-1, 4, 16).sum(2) / 4
        heads = []
        for a in range(4):
            score = z[:, a]
            if a < soft:
                w = torch.cat([score, miss[i, a, None]]).softmax(0)[:-1]
            else:
                remain = torch.cat([1 - score.flip(0).sigmoid(), score.new_ones(1)]).cumprod(0)
                w = score.sigmoid() * torch.cat([score.new_ones(1), remain])[: len(score)].flip(0)
            heads.append((w[:, None] * v[idx[m]].double()).sum(0))
        ref.append(torch.stack(heads))
    ref = torch.stack(ref)
    cot = torch.randn(trial.shape, generator=g)
    f = lambda u: torch.autograd.grad((cot * u).sum(), (q, miss, k, v, c))
    diff = float((trial - ref).detach().abs().max())
    grad = max(float((a - b).abs().max()) for a, b in zip(f(trial), f(ref)))
    assert diff < 1.0e-5 and grad < 1.0e-5, (diff, grad)
    return [diff, grad]


def checkrows():
    torch.manual_seed(134)
    steps = 61
    first = torch.zeros(3, steps, dtype=torch.bool)
    first[:, 0] = True
    first[0, [2, 8, 44]] = True
    first[1, [17, 20, 22, 28, 39, 41, 48]] = True
    values = []
    for with_bin in [False, True]:
        net = Association(with_bin)
        if with_bin:
            nn.init.normal_(net.extra.weight, std=0.02)
        net.age.data.fill_(0.2)
        h = torch.randn(3, steps, 256)
        a = torch.randn_like(h)
        key, val = net.write(h, a)
        store = History([1, 2, 3])
        store.append(
            dict(
                first=first,
                life=first.cumsum(1),
                value=val,
                key=key,
                terminal=first.roll(-1, 1),
                cat=torch.randint(0, 256, (3, steps)),
            )
        )
        with torch.no_grad():
            for mode in ("on", "cut", "deny", "wrong"):
                actual = net(h, store, mode)
                db = History(store.ids)
                ref = []
                for i in range(steps):
                    db.append({k: v[:, i : i + 1] for k, v in store.rows.items()})
                    ref.append(net(h[:, i : i + 1], db, mode))
                diff = float((actual - torch.cat(ref, 1)).abs().max())
                assert diff < 2.0e-5, (diff, mode)
                values.append(diff)
            # A perturbation just before the cutoff cannot be read. An earlier life is available at reset.
            for t in (6, 20, 42):
                z = store.overlay()
                z.rows["value"] = z.rows["value"].clone()
                z.rows["value"][2, t - 4 :] = torch.rand_like(z.rows["value"][2, t - 4 :])
                z.rows["key"] = z.rows["key"].clone()
                z.rows["key"][2, t - 5 :] = 0
                same = (net(h, z) - net(h, store)).abs()
                assert same[2, : t + 1].max() == 0 and same[2, t + 1 :].max() > 0
            w = store.overlay()
            before = store.rows["key"].clone()
            w.append({k: v[:, :1] for k, v in w.rows.items()})
            assert w.t == steps + 1 and store.t == steps and torch.equal(store.rows["key"], before)
    return values


def testindex():
    layout.RUN = D
    n = 0
    for g in (28, 30, 35):
        for j in (0, 15, 23):
            a = lane(g, j)
            orig = layout.lane(g, j)
            d, _ = layout.inventory(orig)
            np.testing.assert_array_equal(a.ix.start, d["a"][:, S])
            np.testing.assert_array_equal(a.ix.count, d["amount"][:, S])
            np.testing.assert_array_equal((a.ix.src // N) * 81 + S[a.ix.src % N], d["src"])
            n += a.n * N
    return n


if __name__ == "__main__":
    info = dict(mixed=checkseg(2), soft=checkseg(4), messages=checkrows(), indexed=testindex())
    print(info)
    (ROOT / "audit.json").write_text(json.dumps(info, indent=1) + "\n")
