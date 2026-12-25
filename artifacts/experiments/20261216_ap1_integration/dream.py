"""A sampled proprioceptive prior, a sensed diagnostic and matched suppression of place evidence."""

from .common import CPU, Data, M, OLD, OUT, eye, make, np, prior, read, save, time, torch
from types import SimpleNamespace
from saccade.eval.ap1 import sample_fixation


def rng(key):
    return torch.Generator().manual_seed(key)


def prefix(m, c, n, seed):
    B = len(c["frames"])
    obs = m.perception(c["frames"][:, :n], c["fixation"][:, :n])
    old, new = m.record.scan(obs.p, c["first"][:, :n], m.record.zero(B, CPU))
    b = m.belief
    emb = b.percept_embed(obs, new)
    y, carry = b(b.tokens(emb, *(c[k][:, :n] for k in ("reward", "terminated", "action"))), b.initial(B, CPU))
    bp = y[:, 1::2]
    pred = b.memory(torch.cat((torch.zeros_like(bp[:, :1]), bp[:, :-1]), 1))
    den = m.denoiser
    bank = M.PlaceStream(den.place, B, CPU)
    cache = den.new_cache()
    for j in range(n):
        sl = slice(j, j + 1)
        pos = c["position"][:, sl]
        fix = obs.fix[:, sl]
        bank.read(pos, c["ts"][:, sl], c["episode"][:, sl], fix)
        cache = M.context_pass(
            den,
            tuple(x[:, sl] for x in obs.parts()),
            c["prev_action"][:, sl],
            (pred[:, sl], old[:, sl]),
            fix,
            cache,
            m.cfg,
            rng(seed + j),
            place=bank,
            pos=pos,
        )
    return SimpleNamespace(
        bank=bank,
        cache=cache,
        pred=bp[:, -1:].clone(),
        carry=carry,
        record=new[:, -1:].clone(),
        pos=pos.clone(),
        p=obs.p[:, -1].clone(),
        v=obs.v[:, -1].clone(),
    )


def branch(state):
    return SimpleNamespace(**{**vars(state), "bank": state.bank.fork()})


def advance(m, E, h, st, c, t, key, arm, true_p, true_v):
    den = m.denoiser
    a = c["prev_action"][:, t : t + 1]
    B = len(a)
    choose_u = torch.rand(B, generator=rng(key), dtype=torch.float64)
    motion, lp = h.sample(st.p, st.v, a[:, 0], choose_u)
    truth = c["position"][:, t] - c["position"][:, t - 1]
    real, _ = h.sample(true_p, true_v, a[:, 0], choose_u)
    prob = lp.exp()[torch.arange(B), h.index(truth)]
    if arm == "sensed":
        motion = truth
    new = st.pos + motion[:, None]
    fix = torch.ones(B, 1, 2, dtype=torch.long)
    if arm == "prior":
        st.bank = M.PlaceStream(den.place, B, CPU)
    st.bank.read(new, c["ts"][:, t : t + 1], c["episode"][:, t : t + 1], fix)
    memory = m.belief.memory(st.pred), st.record
    head = m.outcome
    f = head.features(st.pred, None)
    g = rng(key + 1)
    rr = head.sample_reward(f, g)
    dead = torch.rand(rr.shape, generator=g) > head.cont_logit(f, rr).sigmoid()

    def look(p, v):
        look_rng = rng(key + 2)
        pc, vc = M.context_noise((p, v), E.context / den.k_max, look_rng)
        return sample_fixation(
            E, pc, vc, a, memory, torch.rand((B, 1), dtype=torch.float64, generator=look_rng), new
        )

    parts, chosen = M.sample(
        den,
        [(81, 16), (9, 64), (8,)],
        a,
        memory,
        fix,
        st.cache,
        m.cfg,
        rng(key + 3),
        choose=look,
        place=st.bank,
        pos=new,
    )
    st.cache = M.context_pass(
        den, parts, a, memory, chosen, st.cache, m.cfg, rng(key + 4), place=st.bank, pos=new
    )
    st.record = m.record.scan(parts[0], torch.zeros_like(a, dtype=torch.bool), st.record[:, 0])[1]
    obs = M.Percept(*parts, chosen)
    y, st.carry = m.belief(
        m.belief.tokens(m.belief.percept_embed(obs, st.record), rr, dead, c["action"][:, t : t + 1]), st.carry
    )
    st.pred = y[:, 1:2]
    st.pos = new
    st.p = parts[0][:, 0]
    st.v = parts[2][:, 0]
    return dict(
        p=st.p.half(),
        v=st.v.half(),
        step=motion,
        real=real,
        prob=prob,
        fix=chosen[:, 0],
        mean=(head.bin_logp(f).exp() * head.bin_value).sum(-1)[:, 0],
        rew=rr[:, 0],
        death=dead[:, 0],
        nll=-head.reward_logp(f, c["reward"][:, t : t + 1])[:, 0],
    )


@torch.no_grad()
def run():
    start = time.monotonic()
    data = Data()
    m, cfg, ctl = make()
    E = eye(m, ctl, "published")
    E.context = cfg["edm"]["shortcut"]["context_signal"]
    h = prior()
    items = read(OLD / "extra_games.json")
    batch = 8
    specs = [(data.idx[r["key"]], r["offset"]) for r in items]
    for left in range(0, len(items), batch):
        name = "dream%03d" % left
        if (OUT / (name + ".npz")).exists():
            continue
        group = specs[left : left + batch]
        c = data.gather(group, 111)
        # Only the 96 real frames up to the cut enter the recurrent states.
        base = prefix(m, c, 96, 420000 + 100 * left)
        real_p, real_v = m.perception.periphery(c["frames"][:, 95:111])
        buf = dict(
            ids=np.array([e for e, _ in group]),
            offset=np.array([j for _, j in group]),
            target=c["position"][:, 96:].numpy() - c["position"][:, 95:-1].numpy(),
            action=c["prev_action"][:, 96:].numpy(),
            r=c["reward"][:, 96:].numpy(),
            before=base.p.half().numpy(),
            light=base.v.half().numpy(),
            factual=real_p[:, 1:].half().numpy(),
            v=real_v[:, 1:].half().numpy(),
        )
        for tag in ["sample", "sensed", "prior"]:
            st = branch(base)
            rows = [
                advance(
                    m, E, h, st, c, 96 + i, 303000 + left * 1000 + i * 10, tag, real_p[:, i], real_v[:, i]
                )
                for i in range(15)
            ]
            for k in rows[0]:
                buf[tag + "_" + k] = torch.stack([r[k] for r in rows], 1).numpy()
        assert np.array_equal(buf["sample_mean"][:, 0], buf["prior_mean"][:, 0])
        assert np.array_equal(buf["sample_step"][:, 0], buf["prior_step"][:, 0])
        assert np.array_equal(buf["sample_step"][:, 0], buf["sample_real"][:, 0])
        assert np.array_equal(buf["sensed_step"], buf["target"])
        save(name, **buf)
        print(left + batch, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
