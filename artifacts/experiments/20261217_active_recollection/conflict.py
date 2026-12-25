"""Do actual changes mislead cue-guided gaze? No new fits. Visible distractors included."""

from .core import np, S, Q, log, load, save, write, torch, C, se
from .orientation import source, feats, train, CELLS, COL, geo, world


def cases():
    d = source("dev")
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    e = d["ep"].numpy()
    t = d["t"].numpy()
    times = d["old_time"][:, COL].numpy()
    old = np.zeros_like(times) - 1
    now = np.zeros_like(times) - 1
    dark = np.zeros_like(t, bool)
    st = np.r_[0, (L["ep_T"].astype(int) + 1).cumsum()[:-1]]
    for ep, r in enumerate(Q.G.episode_grids(L)):
        idx = np.flatnonzero(e == ep)
        v = r["view"].reshape(-1, 63)
        g = r["grid"].reshape(-1, 63)
        p = r["pos"].astype(int)
        h = t[idx]
        current = p[h, None] + geo["offset"]
        clear = ((current >= 0) & (current < 64)).all(2)
        now[idx] = np.where((g[h][:, CELLS] == 0) & clear, v[h][:, CELLS], -1)
        row, col = np.where((times[idx] >= 0) & clear)
        ta = times[idx][row, col]
        relative = current[row, col] - p[ta]
        at = relative @ [9, 1] + 31
        assert (at != 31).all() and (abs(relative) <= [3, 4]).all()
        old[idx[row], col] = np.where(g[ta, at] == 0, v[ta, at], -1)
        dark[idx] = L["s_light"][st[ep] + h] < 0.5
    torch.set_num_threads(1)
    bank = load("cues")
    valid = np.flatnonzero((bank["count"] > 0) & (np.arange(len(bank["count"])) >= 2))
    z = np.isin(old, valid) & (now >= 2) & (old != now)
    a, k = np.where(z)
    can = (now[a] == old[a, k, None]).any(1)
    rng = np.random.default_rng(472226)
    order = rng.permutation(len(a))
    order = order[can[order]]
    if not len(order):
        raise RuntimeError("No competing positions")
    order = order[np.unique(a[order], return_index=True)[1]]
    i, j = a[order], k[order]
    goal = old[i, j]
    target = now[i, j]
    info = dict(
        row=i,
        earlier=times[i, j],
        t=t[i],
        ep=e[i],
        kind=goal,
        new=target,
        dark=dark[i],
        slot=j,
        prior=old[i],
        current=now[i],
        cue=bank["values"][goal, rng.integers(64, size=len(i))],
        replaced=int(len(k)),
        competing=int(can.sum()),
    )
    log("events", len(k), can.sum(), len(i), len(np.unique(e[i])), np.sum(t[i] - times[i, j] > 8))
    return info


@torch.no_grad()
def test():
    z = cases()
    m, _, _ = world("cpu")
    amp = torch.eye(16)[..., None] * m.record.b
    lin = torch.cat([amp.real.flatten(1), amp.imag.flatten(1)], 1) @ m.belief.record_in[0].weight.T
    feats1 = feats("dev", z, lin)
    overlap = (C.WIN[:, :, None] == torch.tensor(CELLS)).any(1).float()
    coverage = (torch.tensor(z["current"] == z["kind"][:, None]).float() @ overlap.T) > 0
    results = {}
    stats = {}
    for tau in (0.875, 1.0, 0.5):
        success = {}
        mistake = {}
        for arm in ("all", "recent", "sight", "clock", "spatial"):
            out = []
            for s in (611, 612):
                model = train(arm, s, None, None)
                y = []
                for seed in range(6):
                    rng = torch.Generator().manual_seed(33271 + seed)
                    scores = torch.cat(
                        [model(feats1, g, rng, tau) for g in torch.arange(len(z["ep"])).split(256)]
                    )
                    y.append((scores.softmax(1) @ overlap.T).argmax(1).numpy())
                out += y
            choice = np.stack(out)
            ok = coverage.numpy()[np.arange(len(z["ep"])), choice]
            prev = overlap.numpy()[choice, z["slot"]] > 0
            results[f"{arm}_{tau}"] = choice
            success[arm] = ok.mean(0)
            mistake[arm] = (prev & ~ok).mean(0)
        e = z["ep"]
        table = {}
        for which, mask in [
            ("all", e >= 0),
            ("older", z["t"] - z["earlier"] > 8),
            ("one", (z["current"] == z["kind"][:, None]).sum(1) == 1),
            ("dark", z["dark"]),
        ]:
            table[which] = {}
            for key in ("recent", "clock", "sight", "spatial"):
                table[which][key] = dict(
                    success=se(e, success["all"], mask, success[key]),
                    lure=se(e, mistake["all"], mask, mistake[key]),
                )
        stats[str(tau)] = table
        log(tau, table["all"]["recent"])
    save("distractors", **z, **results)
    write("conflict", stats)


if __name__ == "__main__":
    test()
