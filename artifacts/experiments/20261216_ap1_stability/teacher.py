"""Late eye teaching labels on factual TRAIN windows under the sampled frozen AP1 snapshots."""

from .base import C, OUT, save, np, output, torch
from saccade.predictive_eye import TRACE


def history():
    cfg = C.ckpt(10)["cfg"]
    eps = C.D.load_split(cfg)["train"]
    with np.load(C.S.LABELS / "s0_train_labels.npz") as a:
        ids = {(int(k), int(n)): i for i, (k, n) in enumerate(zip(a["ep_shard"], a["ep_slot"]))}
    index = {ids[(e.shard, e.slot)]: i for i, e in enumerate(eps)}
    r = np.memmap(C.W / "predictive_gaze.bin", dtype=TRACE, mode="r")
    sites = np.load(C.OUT / "sites.npz")["table"]
    lengths = np.bincount(r["episode"])
    start = np.r_[0, np.cumsum(lengths)[:-1]]
    windows = np.empty(len(r), dtype=np.uint8)
    for group in range(0, len(r), 1024000):
        sub = r[group : group + 1024000]
        windows[start[sub["episode"]] + sub["time"]] = sub["window"]
    # The identities of the streams at each update are enough to recover the actual look tape for each site.
    logs = [
        C.json.loads(line)
        for line in (C.W / "predictive_gaze.jsonl").read_text().splitlines()
        if "passed" not in line
    ]
    edges = np.r_[0, np.cumsum([item["chunk_frames"] for item in logs])]
    current = sites[:, 0].astype(int)
    early = np.arange(608)
    rng = np.random.default_rng(117521)
    # Choose 40 whole packets at each stage. Exclude packets sharing a source game with the first fit.
    train = {}
    for k in range(7, 11):
        frames = edges[current[::16] + 1]
        ok = (
            (frames > 2560000 * (k - 1))
            & (frames <= 2560000 * k)
            & ~np.isin(sites[:, 1], sites[early, 1]).reshape(-1, 16).any(1)
        )
        take = np.sort(rng.choice(np.flatnonzero(ok), 40, False))
        train[k] = (take[:, None] * 16 + np.arange(16)).ravel()
    positions = {6: early, **train}
    # UID and row in the replay trace recovered from S0 identifiers, time, outcome and window. Resolve ties via queue.
    uid_to_ep = np.empty(len(lengths), int)
    streams = C.D.Streams(eps, 16, 8, seed=1)
    # Permutations drawn at episode-queue refill points after 2 uniform coordinates per emitted frame.
    for i, (e, uid) in enumerate(streams.cur):
        uid_to_ep[uid] = e
    for it in range(len(logs)):
        s = logs[it]["chunk_frames"] // 16
        for lane in range(16):
            n = s
            while n:
                (e, uid), t = streams.cur[lane], streams.t[lane]
                k = min(n, eps[e].T + 1 - t)
                C.D.fixation_prior(streams.rng, (k,))
                t += k
                n -= k
                if t > eps[e].T:
                    streams.cur[lane] = streams._pull()
                    eid, u = streams.cur[lane]
                    if u < len(lengths):
                        uid_to_ep[u] = eid
                    t = 0
                streams.t[lane] = t
    tape = {}
    for k, which in positions.items():
        table = []
        for q in which:
            step, j, t, _, _, _, _, at = sites[q]
            s = int(step)
            uid = index[int(j)]
            sl = r[edges[s] : edges[s + 1]]
            hit = (uid_to_ep[sl["episode"]] == uid) & (sl["time"] == int(t)) & (sl["window"] == int(at))
            assert hit.sum() == 1
            row = int(sl["episode"][hit][0])
            t = int(t)
            assert t >= 8 and t + 1 < lengths[row]
            look = windows[start[row] + max(0, t - 31) : start[row] + t + 2]
            assert look[-2] == at
            table.append((uid, t, look))
        tape[k] = table
    return eps, tape, positions, sites


def materialize(eps, group):
    rows = []
    for lane, (e, t, looks) in enumerate(group):
        xy = C.C.CENTRES.numpy()[looks]
        records = [(e, lane + 1, ts, *fix) for ts, fix in zip(range(max(0, t - 31), t + 2), xy)]
        rows.append([None] * (33 - len(records)) + records)
    batch = C.T.tensors(C.D.gather(eps, rows, sensor="artifacts/eda/s0"), C.CPU)
    batch["first"][:, 0] = True
    return batch


def records(m, c):
    b = m.belief
    obs = m.perception(c["frames"], c["fixation"])
    n = len(c["frames"])
    ri, rs = m.record.scan(obs.p, c["first"], m.record.zero(n, c["frames"].device))
    token = b.tokens(b.percept_embed(obs, rs), *(c[k] for k in ("reward", "terminated", "action")))
    st = b.initial(n, c["frames"].device)
    cuts = [0] + [t for t in range(1, 31) if c["first"][:, t].any()] + [31]
    y = []
    for lo, hi in zip(cuts, cuts[1:]):
        st = C.GR.reset_carry(st, c["first"][:, lo])
        state, st = b(token[:, 2 * lo : 2 * hi], st)
        y.append(state[:, 1::2])
    memory = torch.cat(y, 1)
    prior = b.memory(torch.cat([torch.zeros_like(memory[:, :1]), memory], 1))
    return obs, ri, rs, prior, st


@torch.no_grad()
def score(m, c, E, seed, *, locations=None, take_probe=None, dense=False):
    obs, ri, rs, bm, carry = records(m, c)
    n = len(ri)
    den = m.denoiser
    mem = den.place
    cfg = m.cfg
    tc = cfg["edm"]["shortcut"]["context_signal"]
    tau = tc / den.k_max
    q = C.M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max)

    def pad(x):
        return torch.cat([x[:, :1].expand(-1, 8, *x.shape[2:]), x], 1)

    # All sites have eight real previous views. Ignore invalid padding. The upcoming frame cannot write.
    valid = pad(c["valid"])
    valid[:, :8] = False
    run = mem.run(
        mem.empty(n, 8, c["frames"].device),
        pad(c["position"]),
        pad(c["ts"]),
        pad(obs.fix),
        pad(c["episode"]),
        valid,
        8,
    )
    memory_b = torch.cat([bm, bm[:, -1:]], 1)
    C.M.place_context(
        den,
        tuple(pad(z) for z in obs.parts()),
        pad(c["prev_action"]),
        (pad(memory_b), pad(ri)),
        pad(obs.fix),
        pad(c["episode"]),
        valid,
        run,
        cfg,
        torch.Generator(device=c["frames"].device).manual_seed(seed + 5),
        pos=pad(c["position"]),
    )
    reads = {k: v[:, 8:] for k, v in run.reads.items()}
    gen = torch.Generator(device=c["frames"].device).manual_seed(seed)
    pc, vc = C.M.context_noise((obs.p, obs.v), tau, gen)
    ng = (1 - tau) * torch.randn(obs.g.shape, generator=gen, device=c["frames"].device)
    past = slice(23, 31)
    ids = torch.arange(n, device=c["frames"].device)
    ts = torch.full_like(ids, 31)
    step = slice(31, 32)
    code = torch.full_like(c["prev_action"][:, step], q)
    angle = den.time_angles(torch.tensor(0.0, device=c["frames"].device), c["position"][:, step]).unsqueeze(
        -3
    )
    base = C.GR.physical_base(den, pc[:, step], vc[:, step], ri[:, step], code, c["prev_action"][:, step])
    tok = C.GR.current_tokens(den, base, bm[:, step], E.rotary, (angle.cos(), angle.sin()))
    x = C.GR.take_windows(tok, E.windows)
    pr = C.M.PlaceReads(mem, {i: z[:, past] for i, z in reads.items()})
    cache = C.GC.prefix_cache(
        den,
        tuple(v[:, past] for v in (pc, tau * obs.g + ng, vc)),
        torch.full((n, 8), q, device=c["frames"].device),
        c["prev_action"][:, past],
        (bm[:, past], ri[:, past]),
        obs.fix[:, past],
        pr,
        c["position"][:, past],
    )
    probe = torch.randint(49, (n,), generator=gen, device=c["frames"].device)
    windows = torch.stack(
        [torch.randperm(49, generator=gen, device=c["frames"].device)[:4] for _ in range(n)]
    )

    if locations is not None:
        windows = torch.as_tensor(locations, device=ids.device)
    if take_probe is not None:
        probe = torch.as_tensor(take_probe, device=ids.device)

    def spread(z):
        return z.repeat_interleave(width, 0)

    def here(fix):
        return C.GC.take_reads(mem, reads, ids, ts, spread, fix)

    def nxt(fix):
        return C.GC.take_reads(mem, reads, ids, ts + 1, spread, fix)

    def branch(w):
        return C.GC.scores(
            m,
            cfg,
            obs,
            c,
            ri,
            rs,
            ids,
            ts,
            w,
            probe,
            seed + 1,
            (pc[:, step], ng[:, step], vc[:, step]),
            (bm[:, step], ri[:, step]),
            cache,
            carry,
            here,
            nxt,
        )

    if dense:
        windows = torch.arange(49, device=ids.device)[None].expand(n, -1)
    chunks = []
    for block in windows.split(7 if dense else 4, dim=1):
        width = block.shape[1]
        chunks.append(branch(block))
    y = torch.cat(chunks, 1)
    if seed % 10000 == 0:
        torch.testing.assert_close(
            y[:, :width], branch(windows[:, :width].flip(1)).flip(1), rtol=0.0002, atol=0.0002
        )
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return dict(
        x=x[ids[:, None], windows].half().cpu().numpy(),
        y=y.cpu().numpy(),
        loc=windows.cpu().numpy(),
        probe=probe.cpu().numpy(),
    )


def main():
    eps, groups, which, s = history()
    output("source matched")
    for k in range(6, 11):
        m, cfg, ctl = C.make(k)
        E = C.eye(m, ctl)
        for j in range(0, len(which[k]), 16):
            name = f"labels{k}_{j:03d}"
            if (OUT / (name + ".npz")).exists():
                continue
            ix = which[k][j : j + 16]
            c = materialize(eps, groups[k][j : j + 16])
            np.testing.assert_array_equal(s[ix, 3], c["reward"][:, 32].numpy())
            np.testing.assert_array_equal(s[ix, 4], c["terminated"][:, 32].numpy())
            batch = score(m, c, E, 10000 * k + j)
            save(name, ix=ix, **batch)
            if j % 64 == 0:
                output(k, j + 16)


if __name__ == "__main__":
    main()
