"""Audit whether a read may depend on inside-chunk statistics. No gradient or optimizer. CPU process only."""

import sys, copy, torch, numpy as np
from maze_cpu import D, R, net, TR, MO, M, DATA, note
from cue_design import Z
from paired import dump

B = 8
P = 8
S = 64
J = 31


def batch(cfg):
    first = int(Z["g"][0])
    eps = [DATA.Episode("artifacts/maze_v2", first, s, 1000, f"maze-v2:{first}:{s}") for s in map(int, Z["j"][:B])]
    rng = np.random.default_rng(62)
    recs = [
        [None] * P + [(s, 1 + s, t, *DATA.fixation_prior(rng, ())) for t in range(S)] for s in range(B)
    ]
    c = DATA.gather(eps, recs, None)
    for b in range(B):
        i = np.where((Z["j"] == eps[b].slot) & (Z["g"] == first))[0][0]
        f = DATA.episode_fields(eps[b])
        assert f["split"] == "probe"
        # Match the redrawn history.
        from maze_cpu import WA

        c["felt"][b, P:, -3:] = WA.facts()[eps[b].key]["colours"].numpy()[Z["goal"][i, :S]]
        c["reward"][b, P + 1 :] = Z["reward"][i, : S - 1]
        assert np.array_equal(c["action"][b, P:], Z["action"][i, :S])
    return c


def edit(c, what):
    cc = copy.deepcopy(c)
    if what == "command":
        a = cc["action"][0, P + J]
        cc["action"][0, P + J] = (a + 1) % 6
        cc["prev_action"][0, P + J + 1] = (a + 1) % 6
    elif what == "reward":
        cc["reward"][0, P + J + 1] = 1.0 - cc["reward"][0, P + J + 1]
    elif what == "film":
        cc["frames"][0, P + J + 1 :] = c["frames"][1, P + J + 1 :]
    else:
        assert what == "own"
    return cc


def forward(base, model, agent, cfg, chunk, when):
    torch.manual_seed(192)
    f = agent.fields
    f.load_state_dict(base)
    f.watching = when != "off"
    orig = f.observe
    queue = []
    if when == "deferred":
        f.observe = lambda *a: queue.append(a)
    prev = torch.zeros(B, P + 1, cfg["belief"]["width"])
    carry = model.belief.initial(B, "cpu")
    record = model.record.zero(B, "cpu")
    st = model.denoiser.place.store(B, P + S + 40, "cpu", blank=P)
    calls = []

    def hear(m, args, v):
        calls.append(v[0][:, : P + J + 1].clone().flatten(2))

    hook = model.denoiser.register_forward_hook(hear)
    a = []
    TR.p1_losses(model, chunk, carry, prev, cfg, np.zeros(B, bool), 0, record, st, aside=a)
    hook.remove()
    assert len(calls) == 1
    motor = agent.motor
    motor.entries = cfg["motor"]["entries"]
    s1 = slice(0, 1)
    dice = torch.Generator().manual_seed(8)
    seen = MO.look_on(model, cfg, MO.each(a[0], lambda x: x[s1]), st.lanes(s1), dice)
    score = motor(f, st.lanes(s1), seen, draw=dice)[0][:, : J + 1].float()
    ask = motor.present(f, seen)[1][: J + 1].float()
    v = dict(denoised=calls[0][:, P:].float(), belief=a[0]["after"][:, : J + 1], motor=score, present=ask)
    if when == "deferred":
        del f.observe
        for args in queue:
            orig(*args)
    v["statistics"] = torch.cat(
        [b.flatten().float() for n, b in f.named_buffers() if n.startswith(("var_", "mean_"))]
    ).nan_to_num()
    f.watching = False
    return v


def delta(u, v):
    x = {}
    for k in u:
        z = (u[k] - v[k]).abs()
        x[k] = dict(absolute=float(z.mean()), worst=float(z.max()), changed=int((z > 0).sum()), size=z.numel())
        if k == "denoised":
            x[k]["across_other_streams"] = float(z[1:].max())
        if k == "motor":
            x[k]["choice"] = int((u[k].argmax(-1) != v[k].argmax(-1)).sum())
            x[k]["at_last"] = float(z[0, -1].max())
    return x


@torch.no_grad()
def main():
    k = int(sys.argv[1])
    model, cfg, agent = net(k)
    c = batch(cfg)
    base = copy.deepcopy(agent.fields.state_dict())
    run = lambda when, what: forward(base, model, agent, cfg, edit(c, what), when)
    now = {}
    for when in ("off", "on", "deferred"):
        a = run(when, "own")
        saved = now[when] = {}
        for what in ("reward", "command", "film"):
            v = run(when, what)
            d = saved[what] = delta(a, v)
            note(when, what, *[key + " " + str(round(m["worst"], 9)) for key, m in d.items()])
            assert d["belief"]["worst"] <= 0.002
            if when != "on":
                for col in ("motor", "present", "denoised"):
                    assert d[col]["worst"] < 0.001, (what, when, d)
        if when == "on":
            ref = a
        if when == "deferred":
            assert torch.equal(a["statistics"], ref["statistics"])
        dump(f"timing_{k}", now)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
