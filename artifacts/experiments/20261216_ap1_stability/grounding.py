"""Optimism controls on factual action tapes. Match exact start belief, vary subsequent observation and outcomes.
Compare the recorded tape separately from simulator repeats with the exact commands."""

from .base import C, A, parts, output, write, np, torch, measure, save
from .rank import payoff


@torch.no_grad()
def run():
    z = A.load_parts("dream", 24)
    parts("game")
    d = C.Data()
    m, cfg, ctl = C.make()
    b = m.belief
    out = m.outcome
    samples = []
    # 96 prior observations through t, 14 suffix inputs and a common final target.
    for j in range(0, 192, 8):
        c = d.gather(list(zip(z["ids"][j : j + 8], z["offset"][j : j + 8])), 111)
        obs = m.perception(c["frames"], c["fixation"])
        rs = m.record.scan(obs.p, c["first"], m.record.zero(8, C.CPU))[1]
        pt = b.percept_embed(obs, rs)
        tok = b.tokens(pt[:, :96], *(c[k][:, :96] for k in ("reward", "terminated", "action")))
        y, state = b(tok, b.initial(8, C.CPU))
        rep = {}
        for arm in ["actual", "sampled", "generated_rewards", "zero"]:
            pred = y[:, -1:]
            carry = state
            records = []
            for t in range(15):
                f = out.features(pred, None)
                logits = out.bin_logp(f).exp()
                mu = (logits * out.bin_value).sum(-1)
                number = logits[..., out.bin_value >= 0.5].sum(-1)
                neg = logits[..., out.bin_value < -0.05].sum(-1)
                gen = torch.Generator().manual_seed(303001 + j * 1000 + t * 10)
                draw = out.sample_reward(f, gen)
                dead = torch.rand(draw.shape, generator=gen) > out.cont_logit(f, draw).sigmoid()
                sl = slice(96 + t, 97 + t)
                records.append(torch.cat([mu, number, neg, draw, dead.float()], -1))
                reward, terminal = c["reward"][:, sl], c["terminated"][:, sl]
                if arm == "sampled":
                    reward = draw
                elif arm == "generated_rewards":
                    reward = torch.as_tensor(z["sample_rew"][j : j + 8, t : t + 1])
                elif arm == "zero":
                    reward = torch.zeros_like(draw)
                y2, carry = b(b.tokens(pt[:, sl], reward, terminal, c["action"][:, sl]), carry)
                pred = y2[:, 1:2]
            pack = torch.stack(records, 1).numpy()
            np.testing.assert_allclose(pack[:, 0, 0], z["sample_mean"][j : j + 8, 0], atol=2e-6)
            np.testing.assert_array_equal(pack[:, 0, 3], z["sample_rew"][j : j + 8, 0])
            rep[arm] = pack
        samples.append(rep)
        if j % 48 == 0:
            output(j + 8)
    r = C.combine(samples)
    save("ground", **r)
    return r


def report(r):
    z = A.load_parts("dream", 24)
    g = parts("game")
    ep = z["ids"]
    score = {}
    y = g["reward"][:, 0]
    dead = g["dead"][:, 0]
    labels = payoff(y, dead, 0.997)
    record = labels[:, 0].sum(1)
    engine = labels[:, 1:].sum(-1).mean(1)
    m = 1.0 - dead[:, 0].astype(float)
    assert m[:, :-1].all()
    real_p = payoff(r["actual"][..., 0], dead[:, 0], 0.997)
    pref = real_p.sum(1)
    score["record_vs_fresh"] = measure(ep, record, y=engine)
    score["corrected_forecast"] = measure(ep, pref, y=record)
    score["teacher_against_fresh"] = measure(ep, pref, y=engine)
    score["sampled_vs_actual"] = measure(ep, payoff(r["sampled"][..., 0], dead[:, 0], 0.997).sum(1), y=pref)
    score["generated_rewards_vs_actual"] = measure(
        ep, payoff(r["generated_rewards"][..., 0], dead[:, 0], 0.997).sum(1), y=pref
    )
    for name in ("sample", "sensed", "prior"):
        p = payoff(z[name + "_mean"], z[name + "_death"], 0.997).sum(1)
        score[name + "_vs_actual"] = measure(ep, p, y=pref)
        score[name + "_vs_fresh"] = measure(ep, p, y=engine)
    # T1 alternative is already an intervention at a real state. It is the same across all matched draws.
    branch = parts("branch")
    other = branch["mean"][:, 0, 1, 0, 0]
    target = g["reward"][:, 1, 1:, 0].mean(1)
    factual = z["sample_mean"][:, 0]
    score["first_alternate"] = measure(ep, other, y=target)
    score["first_recorded"] = measure(ep, factual, y=g["reward"][:, 0, 1:, 0].mean(1))
    cmd = branch["act"][:, 1, 0]
    score["first_other_interact"] = measure(ep, other, cmd == 5, target)
    score["first_other_move"] = measure(ep, other, cmd != 5, target)
    for key, v in score.items():
        print(key, np.round([v["mean"], v["reference"], v["difference"], *v["ci95"]], 5))
    write("grounding", score)


if __name__ == "__main__":
    report(run())
