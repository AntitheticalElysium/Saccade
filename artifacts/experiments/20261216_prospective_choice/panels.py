"""Evaluator design. Only histories through now enter the sampling procedure."""

from .lab import S, Q, D, W, OUT, save, write, np, torch

CTRL = np.asarray(
    [[i] * 4 + [5] for i in [1, 2, 3, 4]] + [[h, v, v, v, 5] for h in [1, 2] for v in [3, 4]], int
)
DIR = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])


def episodes(dev):
    cfg = torch.load(W / "ckpt_10.pt", map_location="cpu", mmap=True, weights_only=False)["cfg"]
    return D.load_split(cfg)["dev" if dev else "train"]


def labels(dev):
    eps = episodes(dev)
    with np.load(S.LABELS / ("s0_dev_labels.npz" if dev else "s0_train_labels.npz")) as f:
        z = {
            k: f[k]
            for k in [
                "ep_shard",
                "ep_slot",
                "ep_T",
                "s_pos",
                "s_sleep",
                "s_view",
                "s_light",
                "t_action",
                "t_reward",
                "t_terminated",
                "s_ach",
            ]
        }
    index = {(a, b): i for i, (a, b) in enumerate(zip(z["ep_shard"], z["ep_slot"]))}
    ids = np.array([index[(x.shard, x.slot)] for x in eps])
    st = np.r_[0, (z["ep_T"].astype(int) + 1).cumsum()[:-1]][ids]
    return eps, z, st, st - ids


def paths():
    d = DIR[CTRL[:, :4]]
    return np.cumsum(np.concatenate((d, d[:, 3:4]), axis=1), axis=1)


def build(dev):
    rng = np.random.default_rng(1119811 + int(dev))
    fill = np.random.default_rng(116111 + int(dev))
    eps, z, src, off = labels(dev)
    nx = paths()
    inside = (np.abs(nx) <= [3, 4]).all(-1)
    assert not inside[:, -1].any()
    routes = 31 + nx @ [9, 1]
    assert (np.abs(nx[:, :3]) <= [3, 4]).all()
    ix = np.where(inside, routes, 31)
    groups = {"dev": np.arange(len(eps))} if dev else {}
    if not dev:
        split = rng.permutation(len(eps))
        groups = dict(train=split[:1400], valid=split[1400:1640])
    for group, games in groups.items():
        if (OUT / (group + "_panel.npz")).exists():
            continue
        rows = []
        cov = []
        feas = []
        ages = []
        eligible = events = 0
        for e in games:
            n = min(eps[e].T - 5, 255) + 1
            if n < 19:
                continue
            t = np.arange(n)
            sl = slice(src[e], src[e] + n)
            pos = z["s_pos"][sl].astype(int)
            obs = z["s_view"][sl].reshape(n, 63)
            past = pos[:, None] + Q.OFF
            pts = pos[:, None] + nx[None, :, -1]

            def h(x):
                return 200 * x[..., 0] + x[..., 1]

            # Last previous occurrence, without using historical object identity.
            codes = (h(past) * (n + 1) + t[:, None]).flatten()
            lookup = np.sort(codes)
            a = h(pts) * (n + 1) + t[:, None]
            prev = lookup[np.searchsorted(lookup, a) - 1]
            age = np.where(
                (prev // (n + 1) == h(pts)) & ((pts >= 0) & (pts < 64)).all(2),
                t[:, None] - prev % (n + 1),
                -1,
            )
            clear = (np.isin(obs[:, ix[:, :4]], [2, 7, 13]) & inside[None, :, :4]).all(-1) & ~z["s_sleep"][
                sl, None
            ].astype(bool)
            ok = (clear.sum(1) >= 2) & (clear & (age > 8)).any(1) & (t >= 16)
            eligible += ok.sum()
            events += n - 16
            broad = rng.choice(t[16:], min(n - 16, 3 if dev else 6), replace=False)
            more = np.setdiff1d(t[ok], broad)
            extra = fill.choice(more, min(len(more), 3 if dev else 6), replace=False)
            for index, times in enumerate((broad, extra)):
                for j in times:
                    rows.append([e, int(j), index])
                    cov.append(ok[j])
                    feas.append(clear[j])
                    ages.append(age[j])
        q = np.array(rows)
        order = np.lexsort((q[:, 1], q[:, 0]))
        q = q[order]
        data = dict(
            rows=q,
            CTRL=CTRL,
            clear=np.array(feas)[order],
            ages=np.array(ages)[order],
            eligible=np.array(cov)[order],
        )
        save(group + "_panel", **data)
        summary = dict(
            games=len(set(q[:, 0])),
            ordinary=int((q[:, 2] == 0).sum()),
            enriched=int(q[:, 2].sum()),
            enriched_games=len(set(q[q[:, 2] == 1, 0])),
            available=int(eligible),
            population=int(events),
            both=int(((data["clear"] & (data["ages"] > 8)).sum(1) > 1).sum()),
        )
        print(group, summary, flush=True)
        write(group + "_panel", summary)


if __name__ == "__main__":
    build(True)
    build(False)
