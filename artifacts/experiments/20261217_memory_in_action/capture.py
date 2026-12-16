"""Shared AP1 evidence. Same clock, same sites, four ridge stores versus raw episodic content."""

from .core import np, torch, M, D, T, S, Q, OLD, W, save, write, time, sys, log, RUN, guard, cat
from saccade.chooser import CENTRES


def camera():
    # The movement alphabet and resolution are learned from the TRAIN odometry stream.
    moves = np.load(OLD.PAST / "train_movement.npy").reshape(-1, 2)
    unit = int(np.gcd.reduce(abs(moves).flatten()))
    steps = np.unique(moves, axis=0)
    x = np.zeros((1, 2), int)
    for _ in range(8):
        x = np.unique((x[:, None] + steps).reshape(-1, 2), axis=0)
    ck = torch.load(W / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)
    g = ck["model"]
    p = "denoiser.place.location."
    w, psi, sel = [g[p + k].double().numpy() for k in ("W", "psi", "world")]
    cells = np.flatnonzero(sel)
    decoded = psi[cells] @ np.linalg.pinv(w).T
    offset = np.rint(decoded / unit).astype(int) * unit
    score = np.cos(offset @ w.T - psi[cells]).mean(1)
    assert len(np.unique(offset, axis=0)) == len(cells)
    # Grading only
    np.testing.assert_array_equal(offset, Q.OFF[cells])
    out = dict(offset=offset, cells=cells, delta=x, unit=unit, steps=steps, freq=w)
    save("camera", **out)
    write(
        "geometry",
        dict(
            unit=unit,
            world=len(cells),
            addresses=len(x),
            max_residual=abs(offset - decoded).max(),
            min_alignment=score.min(),
        ),
    )
    return out


def timeline(pos, times, geo, lag):
    # Sort observations by (learned address, time). Time excluded from each query.
    observed = pos[:, None] + geo["offset"]
    asked = pos[times, None] + geo["delta"]
    size = len(pos) + 1
    span = (
        int(
            max(observed[..., 1].max(), asked[..., 1].max())
            - min(observed[..., 1].min(), asked[..., 1].min())
        )
        + 1
    )

    def encode(v):
        return v[..., 0] * span + v[..., 1]

    token = encode(observed).flatten()
    idx = (token * size + np.arange(len(token)) // len(geo["cells"])).argsort()
    table = token[idx] * size + idx // len(geo["cells"])
    req = encode(asked)
    lo = np.searchsorted(table, req * size)

    def stop(delayed):
        hi = np.searchsorted(table, req * size + np.maximum(0, times[:, None] + 1 - delayed))
        return np.where(hi > lo, idx[hi - 1], -1), hi

    recent, _ = stop(1)
    old, hi = stop(lag)
    first = np.where(hi > lo, idx[lo.clip(max=len(idx) - 1)], -1)
    return recent, old, first, hi - lo, idx, lo, hi


def cache(mem, ctx, bank, hidden, asks, geom, ctrl, check):
    dev = ctx.pos.device
    tim = []
    pieces = []
    sums = []
    sample = hidden.detach().cpu().numpy()[:, :, geom["cells"]]
    n = sample.shape[0]
    cells = geom["cells"]
    L = len(cells)
    for i, ids in enumerate(asks):
        t = np.asarray(ids)
        seen = ctx.pos[i, 8:].cpu().numpy().astype(int)[: int(ctx.valid[i, 8:].sum())]
        new, old, first, cnt, idx, lo, hi = timeline(seen, t, geom, mem.window + 1)
        total = np.vstack(
            [
                np.zeros((1, sample.shape[-1])),
                sample[i, : len(seen)].reshape(-1, sample.shape[-1])[idx].astype(float).cumsum(0),
            ]
        )
        sums.append(((total[hi] - total[lo]) / np.maximum(cnt[..., None], 1)).astype("f2"))
        tim.extend((i, int(j)) for j in t)
        pieces.append(dict(new=new, old=old, first=first, count=cnt))
    a = cat(pieces)
    a["mean"] = np.concatenate(sums)
    lane, t = torch.as_tensor(np.array(tim), device=dev).T
    j, bucket = np.nonzero(a["old"] >= 0)
    src_t, slot = np.divmod(a["old"][j, bucket], L)
    source = torch.as_tensor(cells[slot], device=dev)
    ii = lane[j]
    tt = t[j] + 8
    assert (src_t <= t[j].cpu().numpy() - mem.window - 1).all()
    pos = ctx.pos[ii, torch.as_tensor(src_t, device=dev) + 8]
    turns = torch.cat([ii[:, None], tt[:, None], pos], 1)
    unique, inv = torch.unique(turns, dim=0, return_inverse=True)
    sizes = torch.bincount(unique[:, 0], minlength=n).tolist()
    limits = np.cumsum([0] + sizes)
    bounds = [(i, int(limits[i]), int(limits[i + 1])) for i in range(n) if sizes[i]]
    group = M.Aligned(ii, tt, None, source, inv, bounds, unique[:, 1], mem.location.phase(unique[:, 2:]))
    out = torch.zeros(len(lane), len(geom["delta"]), 64, dtype=torch.float16, device=dev)
    err = 0.0
    if len(ii):
        v = torch.cat([mem.read(s, f, group) for s, f in enumerate(bank)], -1)
        out[j, bucket] = v.half()
        if check:
            # Reconstruct selected store values using only the eligible prefix in the solve.
            for s, f in enumerate(bank):
                select = torch.arange(0, len(ii), max(1, len(ii) // 16), device=dev)
                w = mem.feature(s, group.g_phase[inv[select]])
                raw = source[select, None] * mem.c + torch.arange(mem.c, device=dev)[None, :]
                i0 = ii[select]
                t0 = tt[select]
                assert not f["use_carry"][i0, t0].any()
                mix = torch.bmm(w[:, None, :], f["up"][i0])[:, 0] * f["visible"][i0, t0]
                y = w @ f["base"].T + torch.bmm(mix[:, None], f["residual"][i0])[:, 0]
                err = max(err, float((y.gather(1, raw) - v[select, s * mem.c : (s + 1) * mem.c]).abs().max()))
            assert err < 0.003, err
    a["store"] = out.cpu().numpy()
    for key in ["new", "old", "first"]:
        idx = a.pop(key)
        obs = sample[lane.cpu().numpy()[:, None], idx // L, idx % L]
        a[key] = np.where(idx[..., None] >= 0, obs, 0).astype("f2")
        a[key + "_time"] = np.where(idx >= 0, idx // L, -1).astype("i2")
    a["count"] = a["count"].astype("i2")
    return a, (lane, t), err


def source(role, split):
    dev = role == "dev"
    eps = split["dev" if dev else "train"]
    if dev:
        offset = D.frame_offsets(eps)
        tape = np.load(W / "s1/results.samples.npz")["gaze_history"]
    else:
        z = np.load(OLD.PAST / "tape.npz")
        offset = z["offset"]
        tape = CENTRES.numpy()[z["window"]]
        assert min(offset) >= 0
    with np.load(S.LABELS / ("s0_dev_labels.npz" if dev else "s0_train_labels.npz")) as f:
        rev = {(s, j): i for i, (s, j) in enumerate(zip(f["ep_shard"], f["ep_slot"]))}
        starts = np.r_[0, f["ep_T"].astype(int).cumsum()[:-1]]
        ts = np.array([starts[rev[(e.shard, e.slot)]] for e in eps])
        exo = f["t_exogenous"].astype(bool)
    return eps, offset, tape, ts, exo


@torch.no_grad()
def extract(m, cfg, src, ids, panel, ge, seed, check=False, audit=False):
    eps, off, tape, st, exo = src
    lens = np.array([min(256, eps[i].T) for i in ids])
    L = int(np.ceil(lens.max() / 32) * 32)
    n = len(ids)
    dev = "cuda"
    requests = []
    rows = []
    for e, ln in zip(ids, lens):
        indexed = np.flatnonzero(panel[:, 0] == e)
        where = np.full(ln, -1)
        where[panel[indexed, 1]] = indexed
        at = np.arange(ln)
        sub = at % 3 == np.random.default_rng(int(e) + 81256).integers(3)
        use = sub | (where >= 0)
        ts = at[use]
        requests.append(ts)
        actions = D.episode_fields(eps[e])["actions_taken"].numpy()
        labels = D.episode_fields(eps[e])["rewards"].numpy()
        h = ts[:, None] + np.arange(8)
        valid = h < len(actions)
        h = np.minimum(h, len(actions) - 1)
        rows.append(
            dict(
                ep=np.full(len(ts), e),
                t=ts,
                panel=where[ts].astype(int),
                sub=sub[ts],
                act=actions[h].astype("i2"),
                reward=labels[h].astype("f"),
                valid=valid,
                expert=valid & ~exo[st[e] + h],
            )
        )
    recs = [
        [(int(e), i + 1, j, *map(int, tape[off[e] + j])) if j < lens[i] else None for j in range(L)]
        for i, e in enumerate(ids)
    ]
    c = T.tensors(D.gather(eps, recs, sensor=cfg["memory"]["sensor"]), dev)

    def core(c):
        obs = m.perception(c["frames"], c["fixation"])
        prior, rs = m.record.scan(obs.p, c["first"], m.record.zero(n, dev))
        b = m.belief
        y, _ = b(
            b.tokens(b.percept_embed(obs, rs), c["reward"], c["terminated"], c["action"]), b.initial(n, dev)
        )
        bp = y[:, 1::2]
        bc = b.memory(torch.cat([torch.zeros_like(bp[:, :1]), bp[:, :-1]], 1))

        def pad(x):
            return torch.cat([x[:, :1].expand(-1, 8, *x.shape[2:]), x], 1)

        pos, ts, fix, uid, ok, cmd = [
            pad(c[k]) for k in ("position", "ts", "fixation", "episode", "valid", "prev_action")
        ]
        ok[:, :8] = False
        mem = m.denoiser.place
        run = mem.run(mem.empty(n, 8, dev), pos, ts, fix, uid, ok, 8)
        factors = []
        orig = mem.solve

        def grab(s, *args, **kwargs):
            o = orig(s, *args, **kwargs)
            assert s == len(factors)
            factors.append(o[2])
            return o

        mem.solve = grab
        try:
            M.place_context(
                m.denoiser,
                tuple(pad(x) for x in obs.parts()),
                cmd,
                (pad(bc), pad(prior)),
                fix,
                uid,
                ok,
                run,
                cfg,
                gen=torch.Generator(device=dev).manual_seed(seed),
                pos=pos,
            )
        finally:
            mem.solve = orig
        a, (i, t), gap = cache(mem, run, factors, obs.p, requests, ge, c, check)

        def pack(x):
            return x[i, t].half().cpu().numpy()

        past = c["prev_action"][i[:, None], (t[:, None] - torch.arange(7, -1, -1, device=dev)).clamp_min(0)]
        out = dict(
            b=pack(y[:, ::2]),
            g=pack(obs.g),
            p=pack(obs.p),
            v=pack(obs.v),
            fix=pack(obs.fix),
            rec=pack(b.record_in[0](rs)),
            past=past.cpu().numpy().astype("i2"),
            pos=c["position"][i, t].cpu().numpy().astype("i2"),
        )
        return {**a, **out}, gap

    out, err = core(c)
    if check:
        q = np.array([x[len(x) // 2] for x in requests])
        past = np.arange(L)[None, :] <= q[:, None]
        c["action"][torch.arange(n), torch.tensor(q)] = 0
        c["frames"][~past] = 0
        c["reward"][~past] += 3
        c["position"][~past] += 37
        c["prev_action"][~past] = 0
        alt, _ = core(c)
        use = np.concatenate([t <= r for t, r in zip(requests, q)])
        differences = {k: float(abs(v[use].astype(float) - alt[k][use]).max()) for k, v in out.items()}
        assert differences["store"] <= 0.125 and not any(v for k, v in differences.items() if k != "store"), (
            differences
        )
        if audit:
            diff = out["store"][use].astype(float) - alt["store"][use]
            now = cat(rows)
            fields = {k: v[use] for k, v in {**out, **now}.items()}
            assert np.any(diff)
            save("prefix", **fields, alternate=alt["store"][use], timestamps=q, game_ids=ids)
        else:
            write("capture_check", dict(replay=err, changed_max=differences))
        log(differences, err)
    return {**cat(rows), **out}


def run(role):
    m, cfg, split = OLD.make()
    ge = camera()
    sample = role == "check"
    for part in ["valid", "train", "dev"] if role == "all" else ["valid" if sample else role]:
        src = source(part, split)
        z = OLD.data(part + "_panel")["rows"]
        games = np.unique(z[:, 0])
        order = sorted(games, key=lambda j: src[0][j].T)
        if sample:
            order = order[-4:]
        tic = time.monotonic()
        for k in range(0, len(order), 4):
            name = f"views_{part}_{k:04d}"
            if not sample and (RUN / (name + ".npz")).exists():
                continue
            guard()
            v = extract(m, cfg, src, order[k : k + 4], z, ge, 127991 + k, sample)
            if not sample:
                save(name, **v)
            if k % 80 == 0:
                log(
                    part,
                    k,
                    len(order),
                    round(time.monotonic() - tic, 1),
                    torch.cuda.max_memory_allocated() / 2**30,
                )


if __name__ == "__main__":
    run(sys.argv[1])
