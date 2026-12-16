"""Real sensory opportunity above the current view. No substitution chosen by future motion or predicted quality."""

from .common import C, OUT, data, guard, log, save, np, torch, archive
import sys

LIM = 192


def assignment(role):
    table = archive("forks_" + role)["rows"]
    ix = np.flatnonzero(table[:, 1] < LIM)
    epi, at, n = np.unique(table[ix, 0], return_index=True, return_counts=True)
    length = table[ix[at + n - 1], 1] + 1
    # Keep comparable lengths in a CPU micro-batch. The chronological recurrent state starts at reset.
    order = np.argsort(length, kind="stable")
    return table, [(epi[i], int(length[i]), ix[at[i] : at[i] + n[i]]) for i in order]


@torch.no_grad()
def get(m, d, table, group):
    ep, off, tape, _, _ = d
    b = m.belief
    n = len(group)
    length = max(k[1] for k in group)
    idx = np.concatenate([item[2] for item in group])
    lane = np.repeat(np.arange(n), [len(k[2]) for k in group])
    z = table[idx]
    now = z[:, 1]
    source = z[:, 7:9]
    cell = z[:, 9:11]
    assert (now[:, None] - source > 8).all()
    record = m.record.zero(n, "cpu")
    carry = b.initial(n, "cpu")
    buf = []
    last = np.zeros((len(z), 8), int)
    for i, (e, t) in enumerate(z[:, :2]):
        last[i] = C.D.episode_fields(ep[e])["actions_taken"][t - 8 : t].numpy()
    for lo in range(0, length, 20):
        hi = min(lo + 20, length)
        rows = [
            [(int(e), j + 1, t, *map(int, tape[off[e] + t])) if t < end else None for t in range(lo, hi)]
            for j, (e, end, _) in enumerate(group)
        ]
        c = C.T.tensors(C.D.gather(ep, rows), C.CPU)
        obs = m.perception(c["frames"], c["fixation"])
        ri, rs = m.record.scan(obs.p, c["first"], record)
        record = rs[:, -1].clone()
        y, carry = b(
            b.tokens(b.percept_embed(obs, rs), *(c[k] for k in ("reward", "terminated", "action"))), carry
        )
        use = (now >= lo) & (now < hi)
        if use.any():
            a = lane[use]
            t = now[use] - lo
            assert np.array_equal(c["action"][a, t].numpy(), z[use, 2])
            rec = m.denoiser.record_read(ri[a, t])
            buf.append(
                dict(
                    idx=idx[use],
                    b=y[a, 2 * t].numpy(),
                    p=obs.p[a, t].half().numpy(),
                    v=obs.v[a, t].half().numpy(),
                    g=obs.g[a, t].half().numpy(),
                    fix=obs.fix[a, t].numpy(),
                    rec=rec.half().numpy(),
                    prev=last[use],
                )
            )
        if lo == 0:
            hist = torch.empty((n, length, 81, 16), dtype=torch.float16)
            gl = torch.empty((n, length, 8), dtype=torch.float16)
        hist[:, lo:hi] = obs.p
        gl[:, lo:hi] = obs.v
    panel = C.combine(buf)
    key = np.argsort(panel["idx"])
    seq = np.argsort(idx)
    assert np.array_equal(panel["idx"][key], idx[seq])
    panel = {k: x[key] for k, x in panel.items()}
    panel["off"] = torch.cat([hist[lane[:, None], source, cell], gl[lane[:, None], source]], -1).numpy()[seq]
    panel["age"] = (now[:, None] - source)[seq]
    panel["query"] = z[seq]
    panel["xy"] = C.Q.OFF[cell][seq]
    return panel


def run(role, begin=0, end=100000):
    guard()
    m, cfg, _ = C.make()
    d = data(cfg, role == "dev")
    table, group = assignment(role)
    log(role, len(group))
    for start in range(begin, min(end, len(group)), 16):
        name = "past_" + role + "_%04d" % start
        if (OUT / (name + ".npz")).exists():
            continue
        guard()
        batch = group[start : start + 16]
        if len(batch[0]) == 0:
            break
        cuts = []
        for j in range(0, len(batch), 4):
            cuts.append(get(m, d, table, batch[j : j + 4]))
        combined = C.combine(cuts)
        save(name, **combined)
        if start % 64 == 0:
            log(role, start, max(g[1] for g in batch))


if __name__ == "__main__":
    run(sys.argv[1], *map(int, sys.argv[2:]))
