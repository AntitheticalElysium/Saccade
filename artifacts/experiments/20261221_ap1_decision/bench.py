"""Marginal private-history cost at identical AP1 weights. Only the ordinary real gradients are applied."""

from pathlib import Path
import sys, time, json, hashlib, os

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent / "20261220_aw1_campaign"))
import continue_world as C
from net import M
from net import torch, np, setup, DEV, guard
from saccade import train as T, data as D
from types import SimpleNamespace as NS

C.RUN = R / "run"


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def branches(a, chunk, orig, tap, k):
    idx = list(range(len(orig)))
    c = T.tensors(D.select(chunk, orig), DEV)
    place = {key: val[idx] for key, val in a.place.items()}
    v = NS(
        st=M.carry_rows(a.carry, idx),
        rec=a.record[idx],
        cache=a.cache[idx],
        place=place,
        c=c,
        pred=tuple(torch.stack([tap[i][1][j] for i in orig]) for j in range(3)),
        real=tuple(torch.stack([tap[i][0][j] for i in orig]) for j in range(3)),
    )
    return v


def masks(v, k, p):
    t = torch.arange(v.pred[0].shape[1], device=DEV)
    j = (t + k) % 8
    ok = v.c["valid"][:, p:] & ~v.c["first"][:, p:]
    repl = (j < 4)[None] & ok
    # Score only intact frames with at least one earlier substitution in their own four-frame history.
    present = torch.zeros_like(ok)
    ids = v.c["episode"][:, p:]
    for gap in range(1, 5):
        present[:, gap:] |= repl[:, :-gap] & (ids[:, gap:] == ids[:, :-gap])
    return repl, (j >= 4)[None] & ok & present


def replay(m, v, k, mode, debug=None):
    p = 8
    c = v.c
    writes, score = masks(v, k, p)
    if mode == "clean":
        writes = torch.zeros_like(writes)
    with T.autocast(DEV, m.cfg):
        fix = c["fixation"]

        def repl(x, y):
            return torch.cat([x[:, :p], torch.where(M._bcast(writes, y), y.to(x.dtype), x[:, p:])], 1)

        xs = tuple(repl(x, y) for x, y in zip(v.real, v.pred))
        first = c["first"]
        rec, after = m.record.scan(m.record.input(xs[0], xs[1], fix), first, v.rec)
        ob = M.Percept(*[q[:, p:] for q in xs], fix[:, p:])
        emb = m.belief.percept_embed(ob, after[:, p:])
        seq = first[:, p:].long().cumsum(1).repeat_interleave(2, 1)
        hidden, _ = m.belief(
            m.belief.tokens(emb, *[c[n][:, p:] for n in ["reward", "terminated", "action"]]), v.st, seq
        )
        pri = torch.cat([v.cache.to(hidden.dtype), hidden[:, 1::2][:, :-1]], 1) * (~first)[..., None]
        place = m.denoiser.place.run(v.place, c["position"], c["ts"], fix, c["episode"], c["valid"], p)
        seed = torch.Generator(device=DEV).manual_seed(552721 + k)
        sc = m.cfg["edm"]["shortcut"]
        boot = torch.zeros(len(first), dtype=torch.bool, device=DEV)
        levels = [M.shortcut_levels(first.shape, 8, boot, DEV, seed) for _ in range(2)]
        noise = tuple(torch.randn(z.shape, dtype=z.dtype, device=DEV, generator=seed) for z in xs)
        result = M.shortcut_loss(
            m.denoiser,
            xs,
            c["prev_action"],
            (m.belief.memory(pri), rec),
            fix,
            c["episode"],
            c["valid"],
            sc,
            boot,
            True,
            levels,
            noise,
            place=place,
            pos=c["position"],
        )[:, p:]
        if debug is not None:
            assert not torch.any(writes & score)
            for orig, mod in zip(v.real, xs):
                assert not orig.requires_grad and torch.equal(orig[:, p:][score], mod[:, p:][score])
            debug.update(
                terms=result.detach(), prior=pri.detach(), rec=rec.detach(), use=writes, targets=score
            )
    return (result * score).sum() / score.sum().clamp_min(1), score.sum()


def validate(m, v, k):
    old = [q.clone() for q in [v.rec, v.cache, *v.place.values()]]
    clean = {}
    mixed = {}
    late = {}
    with torch.no_grad():
        replay(m, v, k, "clean", clean)
        replay(m, v, k, "mix", mixed)
        changed = NS(**vars(v))
        cut = v.pred[0].shape[1] // 2
        changed.pred = tuple(q.clone() for q in v.pred)
        for q in changed.pred:
            q[:, cut:] *= -1
        replay(m, changed, k, "mix", late)
        assert torch.equal(late["terms"][:, :cut], mixed["terms"][:, :cut])
        assert torch.equal(late["prior"][:, : cut + 8], mixed["prior"][:, : cut + 8])
        assert all(torch.equal(x, y) for x, y in zip(old, [v.rec, v.cache, *v.place.values()]))
        assert torch.equal(clean["targets"], mixed["targets"])
        sel = mixed["targets"]
        effect = (clean["terms"] - mixed["terms"])[sel].abs().mean().item()
        assert effect > 0.0
        return dict(earlier_equal=True, stored_equal=True, targets_equal=True, score_effect=effect)


def one(a, s, k, smoke):
    m = a.m
    u = a.start + k
    tic = clock()
    torch.manual_seed(553741 + u)
    size = a.bs
    micro = a.cfg["data"]["accumulate_at_" + str(s)]
    boot = T.bootstrap_rows(a.cfg, 1, u)
    # Reuse only fine-grid student rows, with the recorded target untouched.
    idx = np.random.default_rng(7809 + k).choice(np.flatnonzero(~boot), 2, replace=False).tolist()
    chunk = a.streams.next(s)
    a.ctrl.prepare(chunk, a.streams, a.carry, a.cache, a.record, a.frames, u)
    fw = np.random.default_rng([a.cfg["heads"]["forecast"]["seed"], 1, u]).integers(49, size=(size, s))
    a.opt.zero_grad(set_to_none=True)
    at = clock()
    taps = {}
    incoming = NS(
        carry=M.carry_rows(a.carry, idx),
        record=a.record[idx],
        cache=a.cache[idx],
        place={k: v[idx] for k, v in a.place.items()},
    )
    for rows in np.array_split(np.arange(size), micro):
        chosen = [(j, int(i)) for j, i in enumerate(rows) if i in idx]

        def tap(den, args, out):
            for j, i in chosen:
                if i not in taps:
                    taps[i] = tuple(z[j, 8:].detach().float().clamp(-3, 3) for z in out)

        def keep(x, prev, memo, fix, run):
            for j, i in chosen:
                taps[i] = (tuple(y[j].detach().clone() for y in x), taps[i])
            cb = a.ctrl.capture(rows)
            if cb is not None:
                cb(x, prev, memo, fix, run)

        hook = m.denoiser.register_forward_hook(tap) if chosen else None
        try:
            out = T.p1_losses(
                m,
                D.select(chunk, rows),
                M.carry_rows(a.carry, rows),
                a.cache[rows],
                None,
                a.cfg,
                boot[rows],
                u,
                fw[rows],
                a.record[rows],
                None,
                {key: v[rows] for key, v in a.place.items()},
                gaze_credit=keep,
            )
        finally:
            if hook:
                hook.remove()
        terms = out[0]
        ((m.harmoniser(T.groups(terms)) + terms["noise"]) / micro).backward()
        M.carry_put(a.carry, rows, out[1])
        a.cache[rows] = out[2]
        a.record[rows] = out[3]
        M.place_put(a.place, rows, out[4])
        del terms, out
    mid = clock()
    scale = m.harmoniser.log_sigma[0].exp().detach().clone()
    checks = {}
    measures = {}
    grads = {p: p.grad for p in m.parameters() if p.grad is not None}
    for p in grads:
        p.grad = None
    for mode in np.random.default_rng(38431 + k).permutation(["clean1", "mix1", "mix2"]):
        n = int(mode[-1])
        start = clock()
        v = branches(incoming, chunk, idx[:n], taps, k)
        loss, count = replay(m, v, k, mode[:-1], checks if k == 0 else None)
        weight = count / (size * s + count)
        (weight * loss / scale).backward()
        elapsed = clock() - start
        norm = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0e6, error_if_nonfinite=True))
        assert norm > 0
        measures[mode] = dict(seconds=elapsed, examples=int(count), loss=float(loss.detach()), gradient=norm)
        a.opt.zero_grad(set_to_none=True)
        del loss, count
    checks = validate(m, v, k) if k == 0 else {}
    for p, val in grads.items():
        p.grad = val
    end = clock()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    a.ctrl.learn(s * size)
    for g in a.opt.param_groups:
        g["lr"] = 1.0e-5 * g["lr_scale"]
    a.opt.step()
    a.frames += size * s
    cost = (mid - tic) + (clock() - end)
    return dict(
        step=k,
        reference=cost,
        update=mid - at,
        peak=torch.cuda.max_memory_allocated() / 2**30,
        checks=checks,
        **measures,
    )


def main(s, smoke):
    setup()
    a = C.Continuation("cost_" + str(s) + ("_smoke" if smoke else ""), [])
    logs = []
    for k in range(1 if smoke else 10):
        guard()
        z = one(a, s, k, smoke)
        logs.append(z)
        print(
            s,
            k,
            round(z["reference"], 3),
            *[round(z[q]["seconds"], 4) for q in ("clean1", "mix1", "mix2")],
            z["peak"],
            flush=True,
        )
    (R / f"cost_{s}{'_smoke' if smoke else ''}.json").write_text(json.dumps(logs, indent=1) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), "smoke" in sys.argv)
