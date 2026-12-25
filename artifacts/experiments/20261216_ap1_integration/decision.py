"""Enumerate all current looks. The motor comparison is a forecast-based selector, not a learned actor."""

from .common import (
    C,
    CPU,
    Data,
    F,
    M,
    OUT,
    ckpt,
    combine,
    eye,
    features,
    make,
    np,
    probability,
    save,
    time,
    torch,
)


def forecast(m, obs, state, carry, r, term, options):
    """Return reward expectations for every supplied look and action. No action target enters the pre-look scorer."""
    n, k = options.shape
    b = m.belief
    emb = b.percept_embed(obs, state)
    pt = emb + b.outcome_in(torch.stack((M.SYMLOG(r), term.float()), -1))
    _, cor = b(pt[:, None], carry)
    selectors = b.action(options.flatten())
    j = torch.arange(n).repeat_interleave(k)
    out = []
    for ids in torch.arange(len(j)).split(64):
        x, _ = b(selectors[ids, None], M.carry_rows(cor, j[ids]))
        h = m.outcome.features(x[:, 0], None)
        lp = m.outcome.bin_logp(h)
        out.append((lp.exp() * m.outcome.bin_value).sum(1))
    return torch.cat(out).reshape(n, k)


def factual(m, obs, st, carry, c, ix, t):
    b = m.belief
    h = b.percept_embed(obs, st)
    tok = b.tokens(h[:, None], *(c[k][ix, t, None] for k in ("reward", "terminated", "action")))
    y, _ = b(tok, carry)
    q = m.outcome.features(y[:, 1], None)
    r = c["reward"][ix, t + 1]
    d = c["terminated"][ix, t + 1]
    a = m.outcome.reward_logp(q, r)
    z = m.outcome.cont_logit(q, r)
    return torch.stack([a, F.logsigmoid(torch.where(d, -z, z))], 1)


def choices(data):
    engine = np.load(OUT / "engine.npz")["choices"]
    r = [(int(x[0]), int(x[1])) for x in engine]
    gen = np.random.default_rng(629712)
    ids = gen.choice(np.setdiff1d(np.flatnonzero(data.lengths > 40), engine[:, 0].astype(int)), 256, False)
    r += [(i, int(gen.integers(32, data.lengths[i] - 1))) for i in ids[:128]]
    r += [(i, int(data.lengths[i] - 1)) for i in ids[128:]]
    return r


@torch.no_grad()
def run():
    start = time.monotonic()
    data = Data()
    m, cfg, c10 = make()
    heads = [eye(m, ckpt(i)["fixation_controller"]) for i in range(1, 11)]
    E = eye(m, c10, "published")
    pairs = choices(data)
    outcomes = np.load(OUT / "engine.npz")
    # Matched uniform early history, common random draw at the query.
    result = []
    actions = []
    t = 32
    for j in range(0, len(pairs), 8):
        part = pairs[j : j + 8]
        dest = OUT / ("decision%03d.npz" % j)
        if dest.exists():
            a = dict(np.load(dest))
            if "expected" in a:
                actions.append(a.pop("expected"))
            result.append(a)
            continue
        c = data.gather([(i, z - t) for i, z in part], t + 2, seed=141617)
        obs = m.perception(c["frames"], c["fixation"])
        before, after = m.record.scan(obs.p, c["first"], m.record.zero(len(part), CPU))
        b = m.belief
        y, carry = b(
            b.tokens(
                b.percept_embed(obs, after)[:, :t], *(c[k][:, :t] for k in ("reward", "terminated", "action"))
            ),
            b.initial(len(part), CPU),
        )

        def now(a):
            return a[:, t : t + 1]

        x = features(
            m,
            E,
            now(obs.p),
            now(obs.v),
            y[:, -1:],
            now(before),
            now(c["prev_action"]),
            now(c["position"]),
            805120 + j,
        )
        pp = torch.stack([probability(h, x) for h in heads], 1)
        torch.testing.assert_close(pp[:, 5], probability(E, x), rtol=0, atol=0)
        norm = (x.half().float() - E.mean) / E.std
        logits = torch.stack([h.head(norm) for h in heads], 1)
        assert len(x) == 8
        factual_scores = []
        all_actions = []
        for set_ in torch.arange(49).split(4):
            ix = torch.arange(len(part)).repeat_interleave(len(set_))
            loc = C.CENTRES[set_.repeat(len(part))]
            fine = m.perception.sharp(M.crop(c["frames"][ix, t], loc))
            o = M.Percept(obs.p[ix, t], fine, obs.v[ix, t], loc)
            st = after[ix, t]
            state = M.carry_rows(carry, ix)
            factual_scores.append(factual(m, o, st, state, c, ix, t).reshape(len(part), len(set_), -1))
            if j < 256:
                assert np.array_equal(c["action"][:, t].numpy(), outcomes["choices"][j : j + 8, 2])
                exp = forecast(
                    m,
                    o,
                    st,
                    state,
                    c["reward"][ix, t],
                    c["terminated"][ix, t],
                    torch.arange(17).expand(len(ix), -1),
                )
                all_actions.append(exp.reshape(len(part), len(set_), 17))
        fields = dict(
            ep=np.array([i for i, z in part]),
            time=np.array([z for i, z in part]),
            x=x.half().numpy(),
            prob=pp.numpy(),
            scores=logits.numpy(),
            actual=torch.cat(factual_scores, 1).numpy(),
            r=c["reward"][:, t + 1].numpy(),
            d=c["terminated"][:, t + 1].numpy(),
        )
        result.append(fields)
        if all_actions:
            actions.append(torch.cat(all_actions, 1).numpy())
            save(dest.stem, expected=actions[-1], **fields)
        else:
            save(dest.stem, **fields)
        if j % 32 == 0:
            print("done", j, round(time.monotonic() - start, 1), flush=True)
    save("decision", **combine(result), expected=np.concatenate(actions))


if __name__ == "__main__":
    run()
