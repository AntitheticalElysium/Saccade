"""Counterbalance actual gaze histories and the last observation for action forecasts."""

from .common import CPU, D, Data, GR, OUT, T, combine, dump, make, measure, np, save, time, torch
from .decision import forecast


@torch.no_grad()
def main():
    start = time.monotonic()
    data = Data()
    m, cfg, c = make()
    d = dict(np.load(OUT / "engine.npz"))
    panel = d["choices"]
    b = m.belief
    # Reverse the history padding. Padded rows use a full reset on their first actual frame.
    for j, part in enumerate(np.argsort(panel[:, 1]).reshape(-1, 4)):
        name = f"history{j:03d}"
        if (OUT / (name + ".npz")).exists():
            continue
        ids = panel[part, 0].astype(int)
        t = panel[part, 1].astype(int)
        steps = max(t)
        rec = []
        u = []
        e = []
        for lane, (i, last) in enumerate(zip(ids, t)):
            ep = data.ep[i]
            seed = np.random.default_rng([0, ep.shard, ep.slot])
            xy = np.array([D.fixation_prior(seed, ()) for _ in range(last + 1)])
            fx = data.tape[data.starts[i] : data.starts[i] + last + 1]
            u.append(torch.as_tensor(xy[-1]))
            e.append(torch.as_tensor(fx[-1]))
            rec.append(([None] * (steps - last)) + [(i, lane + 1, h, *v) for h, v in enumerate(xy)])
        d0 = T.tensors(D.gather(data.ep, rec), CPU)
        pub = d0["fixation"].clone()
        for lane, (i, last) in enumerate(zip(ids, t)):
            pub[lane, steps - last :] = torch.from_numpy(
                data.tape[data.starts[i] : data.starts[i] + last + 1]
            )
        # Use exactly the same start states as S1. No processing of left padding by the recurrent belief.
        results = {}
        for tag, fx in [("u", d0["fixation"]), ("e", pub)]:
            state = m.record.zero(4, CPU)
            carry = b.initial(4, CPU)
            for left in range(0, steps, 48):
                sl = slice(left, min(left + 48, steps))
                obs = m.perception(d0["frames"][:, sl], fx[:, sl])
                first = d0["first"][:, sl]
                _, after = m.record.scan(obs.p, first, state)
                state = after[:, -1].clone()
                y = b.tokens(
                    b.percept_embed(obs, after), *(d0[k][:, sl] for k in ("reward", "terminated", "action"))
                )
                del after
                cuts = [0] + [int(i) for i in torch.where(first.any(0))[0] if i > 0] + [first.shape[1]]
                for a, z in zip(cuts, cuts[1:]):
                    if first[:, a].any():
                        carry = GR.reset_carry(carry, first[:, a])
                    _, carry = b(y[:, 2 * a : 2 * z], carry)
            for kind, fix in [("u", torch.stack(u)), ("e", torch.stack(e))]:
                fr = d0["frames"][:, -1]
                z = m.perception(fr, fix)
                final = m.record.scan(z.p[:, None], torch.zeros(4, 1, dtype=torch.bool), state)[1][:, 0]
                exp = forecast(
                    m,
                    z,
                    final,
                    carry,
                    d0["reward"][:, -1],
                    d0["terminated"][:, -1],
                    torch.arange(17).expand(4, -1),
                )
                results[tag + kind] = exp.numpy()
        save(name, ix=part, **results)
        if j % 8 == 0:
            print(j, steps, round(time.monotonic() - start, 1), flush=True)
    score()


def score():
    d = dict(np.load(OUT / "engine.npz"))
    y = d["reward"][:, 1:].mean(1)
    ep = d["choices"][:, 0].astype(int)
    rows = np.arange(len(y))
    mask = np.ptp(y, 1) > 1e-6
    a = combine([dict(np.load(OUT / f"history{j:03d}.npz")) for j in range(64)])
    ix = np.argsort(a["ix"])
    assert np.array_equal(a["ix"][ix], rows)
    r = {}
    s = {}
    for k in ["uu", "ue", "eu", "ee"]:
        z = a[k][ix]
        j = z.argmax(1)
        cost = y.max(1) - y[rows, j]
        s[k] = dict(
            cost=cost,
            best=cost < 1e-6,
            action=j,
            mae=abs(z - y).mean(1),
            factual_error=abs(
                z[rows, d["choices"][:, 2].astype(int)] - y[rows, d["choices"][:, 2].astype(int)]
            ),
        )
    for test, ref in [("ee", "uu"), ("ue", "uu"), ("eu", "uu"), ("ee", "eu"), ("ee", "ue")]:
        r[test + "_" + ref] = {
            k: measure(ep, s[test][k], mask, s[ref][k]) for k in ["cost", "best", "mae", "factual_error"]
        }
        r[test + "_" + ref]["changed"] = measure(ep, s[test]["action"] != s[ref]["action"], mask)
    dump("history", r)
    print(r["ee_uu"]["best"], r["ee_uu"]["cost"])


if __name__ == "__main__":
    main()
