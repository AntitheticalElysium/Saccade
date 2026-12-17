"""Counterfactual fixation before a return. Carry the eye treatment through the actual four memory stores."""

from .core import (
    M,
    W,
    Q,
    S,
    GC,
    np,
    torch,
    C,
    world,
    R,
    coeff,
    LASTDIR,
    DEV,
    load,
    save,
    log,
    RUN,
    exists,
    guard,
    time,
    cat,
    write,
    se,
    sys,
)
from . import acquire
from .associate import pan
from saccade.eval import ap1, ap1_replay as RR


def choose():
    x = dict(np.load(LASTDIR / "run/fresh_dev.npz"))
    e = x["ep"]
    t = x["gap"]
    earlier = t - x["delay"]
    _, L, st, _ = pan.labels(True)
    pos = L["s_pos"].astype(int)
    old = pos[st[e] + t] + Q.OFF[x["cell"]] - pos[st[e] + earlier]
    slot = 31 + old @ [9, 1]
    assert np.all(np.abs(old) <= [3, 4]) and (slot != 31).all()
    peaks = x["start"] != x["end"]
    good = (earlier >= 8) & (x["end"] == x["label"]) & (x["delay"] > 8)
    rng = np.random.default_rng(27134)
    rows = []
    for ep in np.unique(e[good]):
        group = (e == ep) & good
        idx = rng.choice(np.where(group & peaks if (group & peaks).any() else group)[0])

        def aim(k):
            return rng.choice(np.where((C.WIN.numpy() == k).any(1))[0])

        target = aim(slot[idx])
        other = rng.choice(np.where(~np.isin(C.WIN.numpy(), C.WIN.numpy()[target]).any(1))[0])
        rows.append(
            [
                ep,
                earlier[idx],
                t[idx],
                slot[idx],
                x["cell"][idx],
                x["label"][idx],
                peaks[idx],
                target,
                other,
                aim(x["cell"][idx]),
                L["s_light"][st[ep] + earlier[idx]] < 0.5,
            ]
        )
    table = np.asarray(sorted(rows, key=lambda v: v[2]), int)
    save("return_sites", table=table)
    log(
        len(table), table[:, 6].sum(), table[:, -1].sum(), np.quantile(table[:, 2] - table[:, 1], [0, 0.5, 1])
    )


def evaluate(m, cfg, dev, src, table, r, ev, seed, verify):
    n = len(table)
    e, at, t, slot, dst, truth, changed, hit, miss, probe, dark = table.T
    L = (int(max(t)) + 16) // 16 * 16
    d = acquire.frame_batch(src, e, L)
    assert (
        d["position"][np.arange(n), at].cpu().numpy() + Q.OFF[slot]
        == d["position"][np.arange(n), t].cpu().numpy() + Q.OFF[dst]
    ).all()
    d = {k: v.repeat(3, *([1] * (v.ndim - 1))) for k, v in d.items()}
    f = d["fixation"]
    centres = C.CENTRES.to(dev)
    cases = np.tile(at, 3)
    rows = torch.arange(n * 3, device=dev)
    f[rows, cases] = centres[np.r_[hit, miss, hit]]
    c = acquire.prepare(m, cfg, d, seed, True, (rows[2 * n :], at), n)
    obs, ri, rs, tokens, y, pred, bm, code, noise, eps, reads = c
    query = torch.tensor(np.tile(t, 3), device=dev)
    den = m.denoiser

    def select(z):
        return z[rows[:, None], query[:, None] + torch.arange(-8, 0, device=dev)]

    ctx = GC.prefix_cache(
        den,
        tuple(select(x) for x in noise),
        select(code),
        select(d["prev_action"]),
        (select(bm), select(ri)),
        select(f),
        M.PlaceReads(den.place, {s: select(v) for s, v in reads.items()}),
        select(d["position"]),
    )
    bank = M.PlaceStream(den.place, n * 3, dev)
    bank.frame = tuple(d[k][rows, query, None] for k in ["position", "ts", "episode"])
    bank.values = [
        torch.cat([u[rows, query, None, :81], u[rows, query, None, 90:]], 2).flatten(-2)
        for u in reads.values()
    ]
    val = torch.stack([w[rows, query, np.tile(dst, 3)] for w in reads.values()], 1)
    rms = (val[:n] - val[n : 2 * n]).square().mean((1, 2)).sqrt()
    current = torch.arange(n, device=dev)
    # Force identical random variates on both sides of each intervention. Two independent draws.
    ix = current.repeat_interleave(2)
    follow = centres[np.repeat(probe, 2)][:, None]
    seq = dict(hit=(0, 0), miss=(1, 1), blur=(2, 2), hit_store_only=(1, 0))
    out = dict(store=rms)
    if verify:
        seq["repeat"] = (0, 0)
    j = torch.tensor(t, device=dev)[ix]
    timecode = M.shortcut_ladder(cfg)[1]
    qcode = torch.full_like(j[:, None], M.shortcut_code(0, timecode, den.k_max))
    fov = obs.p[ix, j]
    raw_target = M.crop(d["frames"][ix, j], follow[:, 0])
    for key, (a, b) in seq.items():
        i = ix + n * a
        q = ix + n * b
        cc = RR.pick_cache(ctx, i)
        sub = RR.pick_bank(bank, q, follow)
        cm = d["prev_action"][i, j, None]
        state = pred[i, j, None]
        record = ri[i, j, None]
        draw = RR.draw(ev, m, cc, sub, cm, state, record, seed + 8)
        p, v = draw["p"], draw["v"]
        raw = torch.cat((p[torch.arange(len(i), device=dev), np.repeat(dst, 2)], v), 1)
        labels = r(raw)["terr"]
        truth_t = torch.tensor(np.repeat(truth, 2), device=dev)
        out[key + "_hit"] = (labels.argmax(1) == truth_t).reshape(n, 2).float().mean(1)
        out[key + "_mse"] = (
            (p - fov)
            .square()[torch.arange(len(i), device=dev), np.repeat(dst, 2)]
            .mean(1)
            .reshape(n, 2)
            .mean(1)
        )
        # Ask how well the true return's local sharp detail is predicted given the true coarse scene.
        sub.look(follow)
        x = tuple(vv[i, j, None] for vv in (noise[0], eps[1] * 8, noise[2]))
        value = den.step(
            x,
            (code[i, j, None], qcode),
            cm,
            (bm[i, j, None], record),
            follow,
            cc,
            place=sub,
            pos=bank.frame[0][i],
        )[0][1]
        light = obs.v[ix, j]
        cells = M.window(follow[:, 0])
        score = -M.pixel_nll(
            *m.pixels(m.tsp.reconstruct(value[:, 0], light, cells), light, cells), M.cell_pixels(raw_target)
        ).mean((-1, -2))
        out[key + "_visual"] = score.reshape(n, 2).mean(1)
    if verify:
        for tag in ("hit", "mse", "visual"):
            torch.testing.assert_close(out["hit_" + tag], out["repeat_" + tag], rtol=0, atol=0)
    return {k: v.cpu().numpy() for k, v in out.items()}


@torch.no_grad()
def run(test):
    torch.cuda.set_per_process_memory_fraction(0.42)
    m, cfg, s = world()
    acquire.frame_batch.sensor = cfg["memory"]["sensor"]
    src = acquire.capture.source("dev", s)
    R.install(m, coeff()).requires_grad_(False)
    ck = torch.load(W / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)
    ev = ap1.Evaluation(ck, RUN / "unused", True, DEV)
    ev.eye = ev.rollout(m)
    r = S.load_reader(W / "s1/results.reader.pt", W / "ckpt_10.pt", "cuda")
    sites = load("return_sites")["table"]
    if test:
        sites = sites[-2:]
    tic = time.monotonic()
    for lo in range(0, len(sites), 2):
        key = f"returned_{lo:04d}"
        if exists(key) and not test:
            continue
        guard()
        v = sites[lo : lo + 2]
        values = evaluate(m, cfg, DEV, src, v, r, ev, 650012 + lo, test)
        if not test:
            save(key, rows=v, **values)
        if test or lo % 40 == 0:
            log(lo, len(sites), round(time.monotonic() - tic, 2), torch.cuda.max_memory_allocated() / 2**30)


def report():
    d = cat([dict(np.load(p)) for p in sorted(RUN.glob("returned_????.npz"))])
    tab = d["rows"]
    np.testing.assert_array_equal(tab, load("return_sites")["table"])
    e = tab[:, 0]
    results = {}
    for name, u in [
        ("all", e >= 0),
        ("changed", tab[:, 6] == 1),
        ("dark", tab[:, -1] == 1),
        ("long", tab[:, 2] - tab[:, 1] > 64),
    ]:
        out = dict(store_rms=se(e, d["store"], u))
        for k in ["visual", "mse", "hit"]:
            for a, b in [("hit", "miss"), ("hit_store_only", "miss"), ("hit", "blur")]:
                out[a + "_" + b + "_" + k] = se(e, d[a + "_" + k], u, d[b + "_" + k])
        log(name, out["hit_miss_hit"], out["hit_miss_visual"])
        results[name] = out
    save("returned", **d)
    write("return", results)


if __name__ == "__main__":
    if "--select" in sys.argv:
        choose()
    elif "--report" in sys.argv:
        report()
    else:
        run("--test" in sys.argv)
        if "--test" not in sys.argv:
            report()
