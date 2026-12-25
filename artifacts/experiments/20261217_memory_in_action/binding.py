"""Crossed reward edits within INTERACT. No changes to the frozen observation bank or its acquisition."""

from .core import W, np, torch, sys, save, write, measure, restore, log, OLD, RUN, D, T, S, time, guard
from importlib import import_module


def prepare():
    src = restore("ledger")
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    panel = OLD.data("dev_panel")["rows"]
    seq = []
    orig = []
    sizes = L["ep_T"].astype(int)
    st = np.r_[0, (sizes + 1).cumsum()[:-1]]
    off = st - np.arange(len(st))
    for e, n in enumerate(sizes):
        sl = slice(off[e], off[e] + n)
        s = slice(st[e], st[e] + n + 1)
        r = L["t_reward"][sl]
        a = L["t_action"][sl]
        fired = src["fired"][sl]
        paid = np.diff(L["s_ach"][s].astype(int), axis=0)
        at = np.full(22, -1, int)
        times, kinds = np.where(paid > 0)
        ok = (a[times] == 5) & (paid[times].sum(1) == 1) & (abs(r[times] - 1) < 1.0e-6)
        at[kinds[ok]] = times[ok]
        possible = np.where(at >= 0)[0]
        if len(possible) < 2:
            continue

        def alt(k, t):
            v = possible[(possible != k) & (at[possible] + 33 <= t)]
            if at[k] + 33 > t or not len(v):
                return None
            return v[np.argmin(abs(at[v] - at[k]))]

        for k in possible:
            trials = np.where(fired[:, k] & (a == 5) & (paid.sum(1) == 0) & (fired.sum(1) == 1))[0]
            for t in trials:
                other = alt(k, t)
                if other is None:
                    continue
                seq.append([e, t, at[k], at[other], k, other, -1])
                break
            for index in np.flatnonzero(panel[:, 0] == e):
                t = panel[index, 1]
                other = alt(k, t)
                if other is None:
                    continue
                v = src["opportunity"][index]
                credit = v[:, -1, k]
                eligible = (credit >= 0.5) & (v[:, :, other].sum(1) == 0) & (v[:, :-1, k].sum(1) == 0)
                if not eligible.any() or credit.min() > 0:
                    continue
                orig.append([e, t, at[k], at[other], k, other, index])
                break
    a, b = np.array(seq), np.array(orig)
    for name, table in [("real", a), ("plans", b)]:
        assert np.all(table[:, 2:4] + 33 <= table[:, 1, None])
        ids, counts = np.unique(table[:, 4], return_counts=True)
        log(name, table.shape, len(np.unique(table[:, 0])), list(zip(ids.tolist(), counts.tolist())))
        write(
            "cohort_" + name,
            dict(
                trials=len(table),
                games=len(np.unique(table[:, 0])),
                kinds=ids,
                count=counts,
                delays=np.quantile(table[:, 1] - table[:, 2] - 1, [0, 0.25, 0.5, 0.75, 1]),
            ),
        )
    save("cohorts", real=a, plans=b)


@torch.no_grad()
def replay(dev, small=False):
    if dev == "cpu":
        import_module("artifacts.experiments.20261216_ap1_integration.common")
    guard()
    gpu = dev == "cuda"
    if gpu:
        torch.cuda.set_per_process_memory_fraction(0.24)
    m, cfg, _ = OLD.make(dev)
    belief = m.belief
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    ep = S.episodes(L)
    offsets = D.frame_offsets(ep)
    tape = np.load(W / "s1/results.samples.npz")["gaze_history"]
    tables = restore("cohorts")
    z = np.vstack([tables[k] for k in ["real", "plans"]])
    gs = sorted(np.unique(z[:, 0]), key=lambda e: z[z[:, 0] == e, 1].max())
    nout = 3
    start = time.monotonic()
    if small:
        gs = gs[:8]
    result = np.full((len(z), nout, 2), np.nan)
    state = np.zeros((len(z), nout, 256), "f")
    if gpu:
        order = z[:, 1].argsort(kind="stable")
        if small:
            order = order[-16:]
        groups = [order[k : k + 16] for k in range(0, len(order), 16)]
    else:
        groups = [np.where(np.isin(z[:, 0], gs[a : a + 8]))[0] for a in range(0, len(gs), 8)]
    for g, ix in enumerate(groups):
        lo = g * (16 if gpu else 8)
        key = ("cuda_reward%04d" if gpu else "bound%04d") % lo
        q = z[ix]
        if not small and (RUN / (key + ".npz")).exists():
            v = restore(key)
            np.testing.assert_array_equal(v["q"], q)
            result[ix] = v["r"]
            state[ix] = v["b"]
            continue
        n = len(q)
        carry = belief.initial(n * nout, dev)
        record = m.record.zero(n, dev)
        for left in range(0, q[:, 1].max() + 1, 32):
            ticks = np.arange(left, left + 32)
            records = [
                [(int(e), a + 1, int(t), *tape[offsets[e] + t]) if t <= end else None for t in ticks]
                for a, (e, end, *_) in enumerate(q)
            ]
            c = T.tensors(D.gather(ep, records, sensor=cfg["memory"]["sensor"]), dev)
            obs = m.perception(c["frames"], c["fixation"])
            _, rs = m.record.scan(obs.p, c["first"], record)
            record = rs[:, -1].clone()
            emb = belief.percept_embed(obs, rs)

            def expand(x):
                return x[:, None].expand(-1, nout, *x.shape[1:]).clone()

            rew = expand(c["reward"])
            for u in (1, 2):
                mask = torch.tensor((q[:, 1 + u, None] + 1) == ticks[None], device=dev)
                assert (rew[:, u][mask] == 1).all()
                rew[:, u] -= mask.float()
            x = belief.tokens(
                *(v.flatten(0, 1) for v in [expand(emb), rew, expand(c["terminated"]), expand(c["action"])])
            )
            y, carry = belief(x, carry)
            row, j = np.where(ticks[None] == q[:, 1, None])
            if not len(row):
                continue
            y = y.unflatten(0, (n, nout))
            state[ix[row]] = y[row, :, 2 * j].float().cpu().numpy()
            f = m.outcome.features(y[row, :, 2 * j + 1], None)
            p = m.outcome.bin_logp(f).exp()
            result[ix[row], :, 0] = p[..., m.outcome.bin_value >= 0.5].sum(-1).cpu().numpy()
            result[ix[row], :, 1] = (p * m.outcome.bin_value).sum(-1).cpu().numpy()
        if not small:
            save(key, q=q, r=result[ix], b=state[ix])
        if lo % 64 == 0:
            log(
                lo,
                len(z) if gpu else len(gs),
                round(time.monotonic() - start, 1),
                torch.cuda.max_memory_allocated() / 2**30 if gpu else 0.0,
            )
    if small:
        return
    assert np.isfinite(result).all()
    save("gpu_rewards" if gpu else "rewards", table=z, state=state, pred=result)
    k = len(tables["real"])
    x = tables["real"]
    e = x[:, 0]
    y = result[:k, :, 0]
    info = {}
    masks = dict(
        all=e >= 0, long=(x[:, 1] - x[:, 2] > 96), earlier=x[:, 2] < x[:, 3], later=x[:, 2] > x[:, 3]
    )
    for label in np.unique(x[:, 4]):
        masks["item" + str(label)] = x[:, 4] == label
    for name, mask in masks.items():
        info[name] = dict(
            edit=measure(e, y[:, 1], mask, y[:, 2]),
            intact=measure(e, y[:, 0], mask),
            per_game=int(len(np.unique(e[mask]))),
        )
    if gpu:
        ref = restore("rewards")
        np.testing.assert_array_equal(ref["table"], z)
        delta = abs(ref["pred"] - result)
        info["agreement"] = dict(
            average=float(delta.mean()),
            mae_reg=float(delta[:k, :, 0].mean()),
            peak=float(delta.max()),
            max_mib=float(torch.cuda.max_memory_allocated() / 2**20),
        )
    write("binding_native" if gpu else "binding", info)
    log(info["all"], info["long"])


if __name__ == "__main__":
    if "--select" in sys.argv:
        prepare()
    else:
        replay("cuda" if "--gpu" in sys.argv else "cpu", "--smoke" in sys.argv)
