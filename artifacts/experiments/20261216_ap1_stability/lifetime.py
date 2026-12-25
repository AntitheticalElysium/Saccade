"""Real stream from reset versus last 96, at identical positions, looks and observed rewards."""

from .base import C, A, parts, torch, output, np, save, OUT, measure, write
from .rank import payoff


def advance(m, c, carry, record):
    b = m.belief
    obs = m.perception(c["frames"], c["fixation"])
    _, rs = m.record.scan(obs.p, c["first"], record)
    xx = b.tokens(b.percept_embed(obs, rs), *(c[t] for t in ("reward", "terminated", "action")))
    cuts = [0] + [int(i) for i in torch.where(c["first"].any(0))[0] if i > 0] + [xx.shape[1] // 2]
    for a, k in zip(cuts, cuts[1:]):
        if c["first"][:, a].any():
            carry = C.GR.reset_carry(carry, c["first"][:, a])
        y, carry = b(xx[:, 2 * a : 2 * k], carry)
    return y, carry, rs[:, -1].clone()


def boot(m, d, ep, offset):
    steps = max(offset)
    n = len(ep)
    carry = m.belief.initial(n, C.CPU)
    record = m.record.zero(n, C.CPU)
    if not steps:
        return carry, record
    for lo in range(0, steps, 48):
        batch = []
        for i, (e, first) in enumerate(zip(ep, offset)):
            demand = []
            for j in range(lo, min(steps, lo + 48)):
                pos = j - steps + first
                demand.append(None if pos < 0 else (int(e), i + 1, int(pos), *d.tape[d.starts[e] + pos]))
            batch.append(demand)
        c = C.T.tensors(C.D.gather(d.ep, batch), C.CPU)
        _, carry, record = advance(m, c, carry, record)
    return carry, record


@torch.no_grad()
def run():
    d = C.Data()
    m, _, _ = C.make()
    x = A.load_parts("dream", 24)
    game = parts("game")
    n = 8
    for j, take in enumerate(np.argsort(x["offset"]).reshape(-1, n)):
        name = f"life{j:03d}"
        if (OUT / (name + ".npz")).exists():
            continue
        uid = x["ids"][take]
        off = x["offset"][take]
        h0, r0 = boot(m, d, uid, off)
        c = d.gather(list(zip(uid, off)), 111)
        output_values = {}
        for label, h, r in [
            ("full", h0, r0),
            ("short", m.belief.initial(n, C.CPU), m.record.zero(n, C.CPU)),
            ("belief", h0, m.record.zero(n, C.CPU)),
            ("record", m.belief.initial(n, C.CPU), r0),
        ]:
            c["first"][:, 0] = torch.tensor(off == 0) if label != "short" else True
            prefix = {
                k: c[k][:, :95] for k in ("frames", "first", "fixation", "reward", "terminated", "action")
            }
            _, carry, state = advance(m, prefix, h, r)
            tail = {k: c[k][:, 95:110] for k in prefix}

            def forecast(y):
                f = m.outcome.features(y[:, 1::2], None)
                prob = m.outcome.bin_logp(f).exp()
                return torch.stack(
                    [
                        (prob * m.outcome.bin_value).sum(-1),
                        prob[..., m.outcome.bin_value >= 0.5].sum(-1),
                        prob[..., m.outcome.bin_value < -0.05].sum(-1),
                    ],
                    2,
                ).numpy()

            observed = forecast(advance(m, tail, carry, state)[0])
            alt = {k: tail[k][:, :1].clone() for k in tail}
            alt["action"][:, 0] = torch.tensor(game["action"][take, 1, 0])
            alternative = forecast(advance(m, alt, carry, state)[0])
            output_values[label] = observed
            output_values[label + "_alt"] = alternative
        save(name, take=take, **output_values)
        if j % 4 == 0:
            output(j, off.max())
    report()


def report():
    a = parts("life")
    ix = np.argsort(a["take"])
    assert np.array_equal(a["take"][ix], np.arange(192))
    x = A.load_parts("dream", 24)
    ep = x["ids"]
    off = x["offset"]
    g = parts("game")
    base = np.load(OUT / "ground.npz")["actual"][:, :, 0]
    y = payoff(g["reward"][:, 0], g["dead"][:, 0], 0.997).sum(-1)
    result = {}
    totals = {}
    for k in ["full", "short", "belief", "record"]:
        v = a[k][ix]
        total = payoff(v[:, :, 0], g["dead"][:, 0, 0], 0.997).sum(1)
        totals[k] = total
        alt = a[k + "_alt"][ix, 0, 0]
        result[k] = dict(
            recorded=measure(ep, total, y=y[:, 0]),
            fresh=measure(ep, total, y=y[:, 1:].mean(1)),
            absolute=measure(ep, abs(total - y[:, 0])),
            first=measure(ep, v[:, 0, 0], y=g["reward"][:, 0, 1:, 0].mean(1)),
            alternate=measure(ep, alt, y=g["reward"][:, 1, 1:, 0].mean(1)),
            interact=measure(ep, alt, g["action"][:, 1, 0] == 5, g["reward"][:, 1, 1:, 0].mean(1)),
            big=measure(ep, v[:, :, 1].sum(1), y=(g["reward"][:, 0, 0] >= 0.5).sum(1)),
        )
        print(
            k, [(name, round(r["mean"], 5), round(r.get("reference", 0), 5)) for name, r in result[k].items()]
        )
    diff = np.abs(a["short"][ix, :, 0] - base)
    result["overlap"] = dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()))
    assert diff.max() < 0.0005
    for k, sel in [("all", np.ones(len(ep), bool)), ("shorter", off <= 96), ("longer", off > 96)]:
        result[k] = {
            label: measure(ep, totals[label], sel, totals["short"]) for label in ("full", "belief", "record")
        }
    write("lifetime", result)


if __name__ == "__main__":
    run()
