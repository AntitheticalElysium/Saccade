"""CPU check of the handoff. No schedule changes or optimizer updates to the parent.

A short real Craftax stream. Three actor steps allow nonzero readouts,
queries, and updates to the zero-initialized correction. Small offer counts
are for shape and dependency tests only. A second run uses a numbered
snapshot. These are never training examples for the reported pilot.
"""

import sys, io, os, inspect
from context import (
    torch,
    D,
    TR,
    MO,
    M,
    HERE,
    BASE,
    np,
    ACTORS,
    EXPANDED,
    REVIEW,
    fingerprint,
    save,
    MODE,
    configuration,
)
from lessons import lesson, build
from policy import Learners, read_only, C
import stage


def ref():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    sys.path[:0] = [str(HERE.parent / "20261223_writer_review"), str(REVIEW)]
    import cpu
    import light_reduce

    text = inspect.getsource(cpu.cpu)
    expr = "(b + h)[:, :, None, :] - torch.diag_embed(h)"
    assert text.count(expr) == 1 and cpu.M is M
    ctx = vars(cpu).copy()
    exec(text.replace(expr, "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), ctx)
    M.FunctionalMamba3.forward = ctx["cpu"]

    def analytic(y, count, recent, none, lie, key, kin, val, src, where, spans, pair, quality, nt, length, *fresh):
        assert not fresh and pair.ndim == 3
        base, n = spans.long().T
        start = n.cumsum(0) - n
        cluster = torch.arange(len(base)).repeat_interleave(n)
        idx = base[cluster] + torch.arange(len(cluster)) - start[cluster]
        return light_reduce.reduce(
            y,
            count,
            recent,
            none,
            lie,
            key,
            kin,
            val,
            src[idx],
            where,
            torch.stack([start, n], 1),
            pair,
            quality,
            nt,
            length,
        )

    M.AS.Recall.apply = staticmethod(analytic)


def sample(age):
    cfg = configuration(MODE)
    torch.manual_seed(912)
    m = M.M0(cfg).eval()
    if age:
        ck = stage.checkpoint(BASE / f"ckpt_{age:02d}.pt")
        assert not ("aw1" in ck or "motor" in ck)
        assert ck["cfg"] == cfg
        m.load_state_dict(ck["model"])
    else:
        TR.set_location(m, cfg)
        m.denoiser.place.fields.join(25_600_000)
    return m, cfg


@torch.no_grad()
def background(net, cfg, source, count=3, steps=18):
    pre = cfg["data"]["context_prefix"]
    b = len(source.cur)
    store = net.denoiser.place.store(b, pre + count * steps, "cpu", blank=pre)
    carry = net.belief.initial(b, "cpu")
    cache = torch.zeros(b, pre + 1, cfg["belief"]["width"])
    record = net.record.zero(b, "cpu")
    for turn in range(count):
        chunk, y = lesson(source, steps)
        now = {
            k: torch.as_tensor(chunk[k][:, pre - 1 : pre + 1])
            for k in ("reward", "terminated", "first", "valid", "prev_action")
        }
        net.denoiser.place.settle(
            store, now, 1, net.outcome.surprise(cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1])
        )
        side = []
        terms, carry, cache, record = TR.p1_losses(
            net, chunk, carry, cache, cfg, np.zeros(b, dtype=bool), 1, record, store, aside=side
        )
        state = (chunk, side[0], store, y)
        # A generator resumes under the context in which it was entered.
        yield state
        store.t += steps


@torch.no_grad()
def inspect_actors(learners, net, cfg, a, bank):
    f = learners.f
    with read_only(f):
        seen = MO.look_on(net, cfg, a, bank, torch.Generator().manual_seed(0))
        start = seen.row.shape[1]
        assert start > 2 and not any(bool(seen.there[k].any()) for k in f.NEXT)
        gate = C.Offers(next(iter(learners.nets.values())), f, bank, seen, torch.Generator().manual_seed(10))
        alt = MO.Seen(**MO.each(seen.__dict__, lambda x: x.clone()))
        for k, v, _ in alt.layers:
            u = k.shape[-2] - alt.tokens + M.N
            for arr in (k, v):
                arr[:, -1, :, u : u + M.G] += 1
        alt.after[:, -1] += 1
        changed = MO.Seen(**MO.each(seen.__dict__, lambda x: x.clone()))
        for k in f.NEXT:
            changed.codes[k].normal_(10, 2)
        out = {}
        for name, mo in learners.nets.items():
            mem = gate.for_motor(mo)
            first = mo.decide(f, seen, mem)
            delta = mo.decide(f, alt, mem)
            mask = mo.decide(f, changed, mem)
            torch.testing.assert_close(first.logits, mask.logits, atol=0, rtol=0)
            torch.testing.assert_close(first.logits[:, :-1], delta.logits[:, :-1], atol=0, rtol=0)
            err = (first.logits[:, -1] - delta.logits[:, -1]).abs().max()
            if name != "late":
                torch.testing.assert_close(first.plan, delta.plan, atol=0, rtol=0)
                if name != "packed":
                    prior = mo.prepare(f, seen, mem)
                    post = mo.complete(f, seen, mem, prior)[0]
                    torch.testing.assert_close(first.plan, prior[0], atol=0, rtol=0)
                    torch.testing.assert_close(first.final, post, atol=0, rtol=0)
            out[name] = float(err)
            assert (err == 0) if name == "early" else (err > 1e-7)
    return out


def main(age, expand=False):
    variants = EXPANDED if expand else ACTORS
    ref()
    net, cfg = sample(age)
    f = net.denoiser.place.fields
    src = build(D.load_split(cfg)["train"], 1, 8, 10, cfg)
    test = Learners(net, cfg, 6, watch=(0,), device="cpu", kinds=variants)
    for mo in test.nets.values():
        mo.entries = 160
    rows = []
    zero = fingerprint(net.state_dict())
    steps = 4
    stim = background(net, cfg, src, count=steps)
    for i, (chunk, side, bank, y) in enumerate(stim):
        assert torch.is_grad_enabled()
        f.watching = True
        test.begin(i + 1, y)
        test.observe(side, bank, np.array([0]), True)
        f.publish()
        rows.append(test.finish())
        print(i, rows[-1]["scores"], flush=True)
        if i == steps - 1:
            impact = inspect_actors(test, net, cfg, side, bank)
    assert zero == fingerprint(net.state_dict())
    assert all(p.grad is None for p in net.parameters())
    assert all(max(z["scores"][k][2] for z in rows) > 0.0 for k in variants)
    assert all(p.requires_grad for p in f.parameters())
    buf = io.BytesIO()
    torch.save(test.state(), buf)
    mark = fingerprint(test.state())
    del test
    buf.seek(0)
    new = Learners(net, cfg, 6, watch=(0,), device="cpu", kinds=variants)
    new.load(torch.load(buf, map_location="cpu", weights_only=False))
    assert mark == fingerprint(new.state())
    result = dict(
        age=age,
        parameters=sum(p.numel() for p in new.nets["packed"].parameters()),
        stages=rows,
        readout_changes=impact,
        restored=mark,
        unchanged_world=zero,
        offers=160,
    )
    save(f"dry_{age}" + ("_expanded" if expand else ""), result)
    assert not torch.cuda.is_initialized()
    print("OK", impact, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, "--expanded" in sys.argv)
