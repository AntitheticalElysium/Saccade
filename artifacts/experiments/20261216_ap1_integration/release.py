"""Own-gaze prospective DEV replay in CPU precision. Exercise the actual label path including the spatial angles."""

from .common import CPU, Data, F, GC, GR, M, OUT, combine, eye, make, np, probability, save, time, torch
from saccade.predictive_eye import Trace
from types import MethodType


def step(self, args, carry, base):
    raw, p, v, rst, pred, first, valid, reward, done, action, u, pos = args
    b = self.model.belief
    den = self.model.denoiser
    memory = b.memory((pred * (~first)[:, None])[:, None])
    if self.policy == "uniform":
        prob = torch.full((len(raw), 49), 1 / 49)
        feat = None
    else:
        a = den.time_angles(torch.tensor(0.0), pos[:, None]).unsqueeze(-3)
        feat = GR.take_windows(
            GR.current_tokens(den, base, memory, self.rotary, (a.cos(), a.sin())), self.windows
        )
        prob = probability(self, feat)
    assert (valid & ~first).all()
    look = torch.searchsorted(prob.double().cumsum(-1), u[:, None].contiguous()).squeeze(-1).clamp_max(48)
    fix = self.centres[look, None]
    g = self.model.perception.sharp(M.crop(raw, fix[:, 0]))[:, None]
    emb = b.percept_embed(M.Percept(p, g, v, fix), rst)
    tok = b.tokens(emb, reward, done, action)
    z, state = b(tok, carry, backend="contiguous")
    return look, prob, z[:, 1], state, feat


def roots(d):
    gen = np.random.default_rng(121655)
    valid = np.flatnonzero(d.lengths >= 65)
    interior = gen.choice(valid, 128, replace=False)
    ending = gen.choice(
        [i for i in valid if i not in interior and d.l["t_terminated"][d.offset[i] + d.lengths[i] - 1]],
        64,
        False,
    )
    return [(i, int(gen.integers(0, d.lengths[i] - 64)), 0) for i in interior] + [
        (i, d.lengths[i] - 64, 1) for i in ending
    ]


@torch.no_grad()
def run():
    start = time.monotonic()
    data = Data()
    m, cfg, c10 = make()
    eyes = {
        k: eye(m, c10, "candidate" if k == "candidate" else "published")
        for k in ("published", "candidate", "uniform")
    }
    for policy, E in eyes.items():
        E.policy = policy
        E.step = MethodType(step, E)
    den = m.denoiser
    tc = cfg["edm"]["shortcut"]["context_signal"]
    tau = tc / den.k_max
    code = M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max)
    games = roots(data)
    records = []
    for left in range(0, len(games), 8):
        name = f"grade{left:03d}"
        if (OUT / (name + ".npz")).exists():
            records.append(dict(np.load(OUT / (name + ".npz"))))
            continue
        rows = games[left : left + 8]
        n = len(rows)
        seed = 133700 + left
        d = data.gather([(i, t) for i, t, _ in rows], 65, seed)
        gen = torch.Generator().manual_seed(seed)
        tapes = torch.rand((2, n, 33), dtype=torch.float64, generator=gen)
        probe = torch.randint(49, (n,), generator=gen)
        p, v = m.perception.periphery(d["frames"])
        g = m.perception.sharp(M.crop(d["frames"][:, :32], d["fixation"][:, :32]).flatten(0, 1)).unflatten(
            0, (n, 32)
        )
        ri, rs = m.record.scan(p, d["first"], m.record.zero(n, CPU))
        emb = m.belief.percept_embed(M.Percept(p[:, :32], g, v[:, :32], d["fixation"][:, :32]), rs[:, :32])
        y, carry = m.belief(
            m.belief.tokens(emb, *(d[k][:, :32] for k in ("reward", "terminated", "action"))),
            m.belief.initial(n, CPU),
        )
        belief = torch.zeros(n, 33, y.shape[-1])
        belief[:, 32] = y[:, -1]
        pc, vc = M.context_noise((p, v), tau, gen)
        ng = (1 - tau) * torch.randn(n, 65, 9, 64, generator=gen)
        rw, stop = d["reward"][:, 33:], d["terminated"][:, 33:]
        record = dict(
            ep=np.array([e for e, _, _ in rows]),
            end=np.array([k for _, _, k in rows]),
            reward=rw.numpy(),
            death=stop.numpy(),
        )
        for tag, E in eyes.items():
            buf = []
            for tape in tapes:
                audit = Trace(63)
                choice, _ = E(d, 32, carry, belief, m.record.zero(n, CPU), tape, tc, seed, audit)
                choice = choice[:, :-1]
                bp = torch.stack(audit.beliefs, 1)
                h = m.outcome.features(bp[:, 1:], None)
                lp = m.outcome.reward_logp(h, rw)
                cl = F.logsigmoid(torch.where(stop, -1.0, 1.0) * m.outcome.cont_logit(h, rw))
                xy = E.centres[choice[:, -9:-1]]
                past = slice(55, 63)
                fine = m.perception.sharp(M.crop(d["frames"][:, past], xy).flatten(0, 1)).unflatten(0, (n, 8))
                cache = GC.prefix_cache(
                    den,
                    (pc[:, past], tau * fine + ng[:, past], vc[:, past]),
                    torch.full_like(d["prev_action"][:, past], code),
                    d["prev_action"][:, past],
                    (m.belief.memory(bp[:, -10:-2]), ri[:, past]),
                    xy,
                    None,
                    d["position"][:, past],
                )
                z = GC.scores(
                    m,
                    cfg,
                    M.Percept(p, ng, v, d["fixation"]),
                    d,
                    ri,
                    rs,
                    torch.arange(n),
                    torch.full((n,), 63),
                    choice[:, -1:],
                    probe,
                    seed,
                    (pc[:, 63:64], ng[:, 63:64], vc[:, 63:64]),
                    (m.belief.memory(bp[:, -2:-1]), ri[:, 63:64]),
                    cache,
                    audit.carry,
                )[:, 0]
                torch.testing.assert_close(z[:, 0], (lp + cl)[:, -1], rtol=0.0001, atol=0.0001)
                buf.append(
                    dict(choice=choice.numpy(), reward=lp.numpy(), cont=cl.numpy(), visual=z[:, 1].numpy())
                )
            for k in buf[0]:
                record[tag + "_" + k] = np.stack([z[k] for z in buf], 1)
        save(name, **record)
        records.append(record)
        print(left + n, round(time.monotonic() - start, 1), flush=True)
    save("grade", **combine(records))


if __name__ == "__main__":
    run()
