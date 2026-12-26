"""Causal and full-size parameter checks on the checkpoint before comparing organizations."""

from context import MO, M, WORLD, HERE, torch
from stream import Motor, CONFIG
import check_local as t
import inspect, json, sys


def fixture(m, mo, f, cfg, ck):
    code = inspect.getsource(t.seam)
    code = code[: code.index("    rows = []")] + "    return st,seen,history\n"
    ctx = vars(t).copy()
    exec(code, ctx)
    return ctx["seam"](m, mo, f, cfg, ck, 21, 12, 96)


def joined(past):
    nested = {}
    for stage in (False, True):
        for j, kv in zip((3, 7), past):
            nested[j, stage] = tuple(z[:, :, :, 8 * int(stage) : 8 * (int(stage) + 1)].contiguous() for z in kv)
    return nested


def main(d):
    t.dev = dev = torch.device("cuda" if d == "gpu" else "cpu")
    torch.manual_seed(1300)
    m, old, f, cfg, ck = t.load()
    st, x, history = fixture(m, old, f, cfg, ck)
    past = joined(history)
    alt = Motor(cfg, sum(f.moments.values()), "packed").to(dev)
    alt.load_state_dict(old.state_dict())
    alt.entries = old.entries
    if dev.type == "cpu":
        for q in alt.asks.values():
            q.back.register_forward_pre_hook(lambda m, x: (x[0].float(),))
    info = dict(parameters=sum(p.numel() for p in alt.parameters()))
    z = torch.randn(1, 21, cfg["data"]["actions"], device=dev)
    pre = []

    def flat(seq):
        return torch.cat([k.detach().flatten().float() for k in seq])

    for learner, prior, kind in ((old, history, None), (alt, past, "packed"), (alt, past, "parallel"), (old, history, None)):
        if kind is not None:
            alt.kind = kind
        with t.mode():
            out, guess, cache = learner(f, st, x, prior, draw=torch.Generator(dev).manual_seed(10))
        gs = torch.autograd.grad(out, tuple(learner.parameters()), z)
        pre.append((out.detach(), guess.detach(), flat(gs), cache if learner == alt else joined(cache)))
    for k, ix in [("final", 0), ("provisional", 1), ("grad", 2)]:
        info[k] = t.rel(pre[0][ix], pre[1][ix])
    info["cache"] = max(t.rel(a, b)["max"] for i, pair in pre[0][3].items() for a, b in zip(pair, pre[1][3][i]))
    info["separate"] = {k: t.rel(pre[0][ix], pre[2][ix]) for k, ix in [("final", 0), ("provisional", 1), ("grad", 2)]}
    info["repeat"] = {k: t.rel(pre[0][ix], pre[3][ix]) for k, ix in [("final", 0), ("provisional", 1), ("grad", 2)]}
    print("pilot equivalence", info)
    assert info["final"]["changed"] == 0 and info["provisional"]["changed"] == 0 and info["cache"] == 0.0
    assert info["final"]["rel"] < (0.012 if dev.type == "cuda" else 0.0001)
    assert info["grad"]["rel"] < 0.05
    with torch.no_grad(), t.mode():
        mem = old.remember(f, st, x, draw=torch.Generator(dev).manual_seed(10))
        perturb = MO.Seen(**MO.each(x.__dict__, lambda q: q.clone()))
        perturb.after[:, -1] += torch.randn_like(x.after[:, -1]) * 10
        for wk, wv, ok in perturb.layers:
            first = wk.shape[3] - x.tokens + M.N
            for y in (wk, wv):
                y[:, -1, :, first : first + 9] += 5
        info["variants"] = {}
        for kind in CONFIG:
            alt.kind = kind
            r = alt.decide(f, x, mem, past)
            q = alt.decide(f, perturb, mem, past)
            if kind not in ("late", "packed"):
                torch.testing.assert_close(q.plan, r.plan, atol=0, rtol=0)
                first = alt.prepare(f, x, mem, past)
                torch.testing.assert_close(first[0], r.plan, atol=0, rtol=0)
                finish = alt.complete(f, x, mem, first, past)[0]
                torch.testing.assert_close(finish, r.final, atol=0, rtol=0)
            torch.testing.assert_close(r.logits[:, :-1], q.logits[:, :-1], atol=0, rtol=0)
            observed = float((r.logits - q.logits).abs().max())
            if kind == "early":
                assert observed == 0
            else:
                assert observed > 0
            tag = alt.decide(f, x, mem, past, transform=lambda h: -h)
            delta = float((r.final - tag.final).abs().max())
            if kind in ["parallel", "packed", "late"]:
                assert delta == 0
            elif kind != "early":
                assert delta > 0
            info["variants"][kind] = dict(out=observed, after_delta=delta)
    print(info["variants"])
    (HERE / f"check_{WORLD}_{d}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
