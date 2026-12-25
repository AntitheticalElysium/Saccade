"""Exact real stream and one-step control replay, preserving S1 packing and noise."""

from .common import (
    np,
    RR,
    EV,
    save,
    cohort,
    samples,
    info,
    report,
    torch,
    M,
    T,
    S,
    D,
    R,
    DEV,
    RUN,
    setup,
    space,
    npz,
)
import time
import sys
from collections import defaultdict


def pack(v):
    return v.detach().cpu().clone()


def checkpoint(path, obj):
    temp = path.with_suffix(".part")
    torch.save(obj, temp)
    temp.replace(path)


def state(j):
    return RUN / f"site_{j:05d}.pt"


def tape(e):
    return RUN / f"game_{e:04d}.pt"


def restore(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def encode(m, e, ep, fx):
    # First half of saccade.eval.s1.encode. No sampling of fresh fixations.
    path = RUN / f"encoded_{e:04d}.pt"
    if not path.exists():
        space()
        c = T.tensors(D.gather([ep], [[(0, 1, t, int(x), int(y)) for t, (x, y) in enumerate(fx)]]), DEV)
        assert c["frames"].size(1) == ep.T + 1
        with T.autocast(DEV, m.cfg):
            pieces = [
                m.perception(c["frames"][:, a : a + 512], c["fixation"][:, a : a + 512])
                for a in range(0, ep.T + 1, 512)
            ]
            obs = M.Percept(*(torch.cat(q, 1) for q in zip(*[p.parts() for p in pieces])), c["fixation"])
            ri = S.history(m, obs.p, g=obs.g, fix=obs.fix)[0]
            h = S.embed(m, obs, ri)
            b = m.belief(
                m.belief.tokens(h, c["reward"], c["terminated"], c["action"]), m.belief.initial(1, DEV)
            )[0]
            bp = torch.cat([torch.zeros_like(b[:, :1]), b[:, 1::2][:, :-1]], 1)
        v = dict(
            p=pack(obs.p[0].half()),
            g=pack(obs.g[0].half()),
            v=pack(obs.v[0].half()),
            fix=pack(c["fixation"][0]),
            bp=pack(bp[0].float().half()),
            prev_action=pack(c["prev_action"][0]),
            pos=torch.from_numpy(D.position(m.cfg["memory"]["sensor"], ep, np.arange(ep.T + 1))),
        )
        checkpoint(path, v)
    return restore(path)


def context(cache, j):
    return dict(t=cache["t"], kv=[tuple(pack(v[j]) for v in pair) for pair in cache["kv"]])


@torch.autocast("cuda", enabled=False)
def gather_read(a, mem, j):
    if a is None:
        return {}
    u = a.lane == j
    if not u.any():
        return {}
    ix = a.group[u]
    result = dict(
        dst=pack(a.dst[u]),
        src=pack(a.src[u]),
        group=pack(ix),
        times=pack(a.g_time[ix]),
        feat=pack(a.feat[u]),
        alpha=pack(R.weights(mem, a)[u]),
    )
    result["phase"] = pack(a.g_phase[ix])
    return result


def target_rows(rows):
    out = defaultdict(list)
    for i in rows:
        out[i[3]].append(i)
    return out


@torch.no_grad()
def capture(gidx, ids, m, ev, L, rows, fx, st, stop, ref, test=False):
    start = time.monotonic()
    den = m.denoiser
    mem = den.place
    cfg = ev.cfg
    queries = target_rows(rows)
    end = max(queries) + 1
    if test:
        end = min(queries) + 1
    visits = sorted(set(rows[:, 2]))
    take = np.flatnonzero(np.isin(ids, visits))
    B = len(ids)
    records = [
        encode(
            m,
            e,
            S.episodes(dict(ep_shard=[L["ep_shard"][e]], ep_slot=[L["ep_slot"][e]], ep_T=[L["ep_T"][e]]))[0],
            fx[st[e] : st[e + 1]],
        )
        for e in ids
    ]
    uid = torch.arange(1, B + 1, device=DEV)[:, None]
    bank = M.PlaceStream(mem, B, DEV)
    cache = den.new_cache()
    state0 = m.record.zero(B, DEV)
    dummy = torch.ones(B, 1, dtype=torch.long, device=DEV).unsqueeze(-1).expand(B, 1, 2).contiguous()
    # Keep just the visited lanes. One CPU buffer per group. No intervention enters these histories.
    traces = None
    metrics = []
    for lo in range(0, end, 8):
        space()
        # Keep S1's original tile length, even if the last scored visit is mid-tile.
        hi = min(lo + 8, stop)
        tile = RR.slice_chunk(records, lo, hi, DEV)
        before, after = m.record.scan(
            m.record.input(tile["p"]), torch.zeros((B, hi - lo), device=DEV, dtype=torch.bool), state0
        )
        state0 = after[:, -1].clone()
        del after
        for t in range(lo, min(hi, end)):
            j = t - lo
            f = {k: v[:, j : j + 1] for k, v in tile.items()}
            pos = f["pos"]
            clock = torch.full_like(uid, t)
            rec = before[:, j : j + 1]
            with T.autocast(DEV, cfg):
                bank.read(pos, clock, uid, dummy)
                if t in queries:
                    with torch.autocast("cuda", enabled=False):
                        _, a = mem.route(bank.seen, uid, clock, pos, torch.ones_like(uid, dtype=torch.bool))
                    # Exact lane order and batch length matter for the original CUDA RNG.
                    rows_t = queries[t]
                    n = rows_t[0][8]
                    lanes = [0] * n
                    for i, c, e, _, _, _, lane, k, count, _ in rows_t:
                        assert ids[lane] == e and count == n
                        lanes[k] = lane
                    ix = torch.tensor(lanes, device=DEV)
                    seed = 5000000 + gidx * 50000 + t * 5
                    out = RR.draw(
                        ev,
                        m,
                        RR.pick_cache(cache, ix),
                        RR.pick_bank(bank, ix, dummy[ix]),
                        f["prev_action"][ix],
                        f["bp"][ix].float(),
                        rec[ix],
                        seed,
                    )
                    for i in np.unique([q[0] for q in rows_t]):
                        z = next(q for q in rows_t if q[0] == i)
                        _, _, e, _, _, _, lane, k, _, _ = z
                        pred = pack(out["p"][k])
                        target = torch.tensor(ref[i])
                        err = float((pred - target).abs().max())
                        metrics.append((i, err))
                        if not test:
                            checkpoint(
                                state(i),
                                dict(
                                    i=int(i),
                                    e=int(e),
                                    t=int(t),
                                    seed=int(seed),
                                    index=int(k),
                                    n=int(n),
                                    cache=context(cache, lane),
                                    bp=pack(f["bp"][lane].float()),
                                    rec=pack(rec[lane]),
                                    cmd=pack(f["prev_action"][lane]),
                                    pos=pack(pos[lane]),
                                    read=pack(
                                        torch.stack([u[lane, 0].view(M.SLOTS, mem.c) for u in bank.values])
                                    ),
                                    W=pack(bank.W[lane]),
                                    P=pack(bank.P[lane]),
                                    route=gather_read(a, mem, lane),
                                    pred=pred,
                                    light=pack(out["v"][k]),
                                ),
                            )
                    del a, out
                if t == end - 1:
                    break
                cache = M.context_pass(
                    den,
                    tuple(f[k].float() for k in ("p", "g", "v")),
                    f["prev_action"],
                    (m.belief.memory(f["bp"].float()), rec),
                    f["fix"],
                    cache,
                    cfg,
                    EV.generator(DEV, 7300000 + gidx * 50000 + t),
                    place=bank,
                    pos=bank.frame[0],
                )
                w, _ = bank.pending[-1]
                a1, a2, a3 = [torch.stack(q, 1)[take].squeeze(2) for q in zip(*w)]
                if traces is None:
                    traces = {
                        k: torch.empty(len(take), end - 1, *v.shape[1:], dtype=v.dtype)
                        for k, v in [("k", a1), ("v", a2), ("w", a3)]
                    }
                for tag, v in [("k", a1), ("v", a2), ("w", a3)]:
                    traces[tag][:, t].copy_(v)
        if lo % 256 == 0:
            info(
                "step",
                gidx,
                lo,
                end,
                len(metrics),
                round(time.monotonic() - start, 1),
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
    if not test:
        for r, lane in enumerate(take):
            e = ids[lane]
            n = int(rows[rows[:, 2] == e, 3].max())
            checkpoint(tape(e), {k: v[r, :n].clone() for k, v in traces.items()})
        save(f"group_{gidx:02d}", measure=np.asarray(metrics))
    info("group", gidx, len(metrics), max(c for b, c in metrics), round(time.monotonic() - start, 1))


@torch.no_grad()
def run(test):
    m, ev = setup()
    L = cohort()
    v = npz("panel")
    rows = v["rows"]
    h = v["horizon"]
    s = samples()
    ref = s["generated_p"]
    fx = s["gaze_history"]
    st = np.r_[0, (L["ep_T"].astype(int) + 1).cumsum()]
    groups = list(EV.groups(h + 1, lanes=32, limit=2**30))
    selected = sorted(set(rows[:, 5]), reverse=True)
    if test:
        selected = [
            next(
                k
                for k in selected
                if (rows[rows[:, 5] == k, 3].min() >= 9 and len(rows[rows[:, 5] == k]) > 1)
            )
        ]
    tic = time.monotonic()
    for g in selected:
        if not test and (RUN / f"group_{g:02d}.npz").exists():
            continue
        ids = groups[g]
        ids = ids[h[ids] > 0]
        capture(g, ids, m, ev, L, rows[rows[:, 5] == g], fx, st, h[ids].max() + 1, ref, test)
        info("elapsed", round(time.monotonic() - tic, 2))
    if not test:
        v = np.concatenate([npz(f"group_{j:02d}")["measure"] for j in selected])
        assert np.array_equal(np.sort(v[:, 0]), np.unique(rows[:, 0]))
        report(
            "control_replay",
            dict(
                total=len(v),
                different=int((v[:, 1] != 0).sum()),
                max_error=float(v[:, 1].max()),
                elapsed=time.monotonic() - tic,
            ),
        )


if __name__ == "__main__":
    run("--test" in sys.argv)
