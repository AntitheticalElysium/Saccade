"""Disjoint train games and outcome strata for frozen-eye comparisons."""

from .core import np, D, S, W, OLD, LASTDIR, torch, save, write, log


def labels(split):
    with np.load(S.LABELS / ("s0_dev_labels.npz" if split == "dev" else "s0_train_labels.npz")) as f:
        return {
            k: f[k]
            for k in (
                "ep_shard",
                "ep_slot",
                "ep_T",
                "t_action",
                "t_reward",
                "t_exogenous",
                "t_terminated",
                "s_pos",
                "s_light",
                "s_sleep",
            )
        }


def offsets(L, eps):
    rev = {(s, j): i for i, (s, j) in enumerate(zip(L["ep_shard"], L["ep_slot"]))}
    ids = np.array([rev[(e.shard, e.slot)] for e in eps])
    st = np.r_[0, (L["ep_T"].astype(int) + 1).cumsum()[:-1]][ids]
    return st, st - ids


def select():
    cfg = torch.load(W / "ckpt_10.pt", map_location="cpu", mmap=True, weights_only=False)["cfg"]
    s = D.load_split(cfg)
    tried = np.unique(np.concatenate([OLD.data(k + "_panel")["rows"][:, 0] for k in ("train", "valid")]))
    assert len(tried) == 1640
    train = np.random.default_rng(709001).permutation(np.setdiff1d(np.arange(len(s["train"])), tried))
    tape = np.load(OLD.PAST / "tape.npz")
    assert np.min(tape["offset"][train]) >= 0
    geo = dict(np.load(LASTDIR / "run/camera.npz"))
    groups = {"train": train[:1800], "valid": train[1800:2100], "dev": np.arange(len(s["dev"]))}
    out = {}
    for role, ids in groups.items():
        rng = np.random.default_rng(71829 + len(ids))
        eps = s["train" if role != "dev" else "dev"]
        L = labels(role)
        starts, off = offsets(L, eps)
        rows = []
        for i in ids:
            n = min(256, eps[i].T)
            if n <= 9:
                continue
            a = off[i] + np.arange(n)
            u = starts[i] + np.arange(n)
            r = L["t_reward"][a]
            t = L["t_terminated"][a].astype(bool)
            expert = ~L["t_exogenous"][a].astype(bool)
            action = L["t_action"][a]
            # Sensor-only eligibility for a return after absence.
            p = L["s_pos"][u].astype(int)
            x = p[:, None] + geo["offset"]
            token = (x[..., 0] * 10000 + x[..., 1]).ravel()
            o = token.argsort(kind="stable")
            past = np.full(len(o), -1)
            hit = token[o][1:] == token[o][:-1]
            past[o[1:][hit]] = o[:-1][hit] // len(geo["offset"])
            past = past.reshape(n, -1)
            revisited = ((past >= 0) & (np.arange(n)[:, None] - past > 8)).sum(-1)
            time = np.arange(n)
            seq = {}
            for code, test in enumerate([time >= 0, (r > 0) & ~t, (r < 0) & ~t, t, revisited > 0]):
                choices = np.flatnonzero(test & (time >= 9))
                if not len(choices):
                    continue
                j = int(rng.choice(choices))
                seq[j] = seq.get(j, 0) | (1 << code)
            for j, bits in sorted(seq.items()):
                rows.append(
                    [
                        i,
                        j,
                        bits,
                        revisited[j],
                        expert[j],
                        action[j],
                        t[j],
                        int(r[j] != 0),
                        int(L["s_light"][u[j]] < 0.5),
                        eps[i].T,
                    ]
                )
        a = np.asarray(rows, int)
        e, t, mask, returns, x, action, term, changed, dark, length = a.T
        assert len(set(zip(e, t))) == len(a)
        save("sites_" + role, rows=a, ids=ids)
        out[role] = dict(
            games=len(set(e)),
            sites=len(a),
            eligible=[int(np.sum((mask & (1 << k)) != 0)) for k in range(5)],
            expert=int(x.sum()),
            length=int(np.max(t)),
            early=int((t < 64).sum()),
            dark=int(dark.sum()),
        )
        log(role, out[role])
    write("sites", out)


if __name__ == "__main__":
    select()
