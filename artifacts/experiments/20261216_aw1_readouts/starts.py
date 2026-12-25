"""Coherent prefix packing for validating the dream priors. No abbreviated belief or place history.
Save the last four KV rows, the pending writes, and the exact causal ridge state at the cut."""

from .common import C, R, OUT, log, guard, np, torch, dump
from types import SimpleNamespace
import sys
import time

M = C.M


def roots(d):
    items = C.read(C.OLD / "extra_games.json")
    return np.array([(d.idx[s["key"]], s["offset"] + 96) for s in items])


def burn(m, d, rows, seed, audit=False):
    b = m.belief
    den = m.denoiser
    place = den.place
    N = len(rows)
    length = int(rows[:, 1].max())
    pre = 8
    dev = C.CPU
    carry = b.initial(N, dev)
    record = m.record.zero(N, dev)
    pred = torch.zeros(N, 1, 256)
    state = place.empty(N, 8, dev)
    history = None
    tc = m.cfg["edm"]["shortcut"]["context_signal"]
    frames = []
    for lo in range(0, length, 32):
        hi = min(length, lo + 32)
        final = hi == length
        batch = []
        for k, (e, n) in enumerate(rows):
            batch.append(
                [
                    (int(e), k + 1, int(j), *d.tape[d.starts[e] + j]) if j >= 0 else None
                    for j in np.arange(lo, hi) - length + n
                ]
            )
        c = C.T.tensors(C.D.gather(d.ep, batch, sensor="artifacts/eda/s0"), dev)
        ob = m.perception(c["frames"], c["fixation"])
        ri, rs = m.record.scan(ob.p, c["first"], record)
        record = rs[:, -1].clone()
        tok = b.tokens(b.percept_embed(ob, rs), *(c[k] for k in ("reward", "terminated", "action")))
        cuts = [0] + [int(j) for j in torch.where(c["first"].any(0))[0] if j > 0] + [hi - lo]
        yy = []
        for a, z in zip(cuts, cuts[1:]):
            carry = C.GR.reset_carry(carry, c["first"][:, a])
            y, carry = b(tok[:, 2 * a : 2 * z], carry)
            yy.append(y)
        yh = torch.cat(yy, 1)
        prev = torch.cat([pred, yh[:, 1::2]], 1)
        context = b.memory(prev[:, :-1] * (~c["first"])[:, :, None])
        pred = prev[:, -1:].clone()
        noise = M.context_noise(ob.parts(), tc / den.k_max, R.rng(seed + lo))
        if audit:
            frames.append((c, noise, context, ri))
        current = (
            *noise,
            context,
            ri,
            ob.fix,
            c["episode"],
            c["valid"],
            c["ts"],
            c["position"],
            c["prev_action"],
        )
        if history is None:
            history = tuple(x[:, :1].expand(-1, pre, *x.shape[2:]).clone() for x in current)
            history[7].zero_()
        bundle = tuple(torch.cat([x, y], 1) for x, y in zip(history, current))
        history = tuple(x[:, -pre:].clone() for x in bundle)
        # Position the state tap at the final real frame. Nothing attends to right padding.
        cutoff = bundle[0].shape[1]
        if final:
            bundle = tuple(torch.cat([x, x[:, -1:].expand(-1, pre - 1, *x.shape[2:])], 1) for x in bundle)
            bundle[7][:, cutoff:] = False
        pp, gg, vv, bmem, rin, fix, uid, valid, ts, pos, pa = bundle
        run = place.run(state, pos, ts, fix, uid, valid, pre)
        x, ang = den.embed((pp, gg, vv), (bmem, rin), fix)
        cond = den.conds(torch.full_like(pa, M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max)), pa)
        window = den._window(x.shape[1], uid, valid, dev)
        ta = den.time_angles(torch.arange(x.shape[1]), pos, fix)
        cache = []

        def inject(layer, u):
            s = layer // place.share
            if s not in run.reads:
                hidden = u[:, :, : M.NT]
                values = place.chunk(s, hidden, run)
                run.reads[s] = place.tokens(values, fix)
                # Keep the same precision as the live writer across chunk boundaries.
                run.pend[s] = hidden[:, -(pre + place.window) :].clone()
            return place.inject(layer, u, run.reads[s])

        for layer, blk in enumerate(den.blocks):
            args = (ta, window, None, den.phys) if blk.temporal else (ang, None, None, den.phys)
            x, kv = blk(x, cond, *args, place=lambda u: inject(layer, u))
            if blk.temporal:
                cache.append(tuple(z[:, cutoff - den.window : cutoff].clone() for z in kv))
        state = run.next_state()
        run = None
    # At the last frame writes 0..t-5 have been applied. Exactly five are awaiting commitment.
    bank = M.PlaceStream(place, N, dev)
    bank.uid = state["uid"]
    bank.P = state["P"]
    bank.W = state["Wd"] + bank._prior @ (bank.P * place.lam).float()
    for j in range(place.window + 1):
        ix = slice(j, j + 1)
        bank.frame = (
            state["pend_pos"][:, ix],
            ts[:, cutoff - 5 + j : cutoff - 4 + j],
            state["pend_uid"][:, ix],
        )
        bank.fix = state["pend_fix"][:, ix]
        bank.capture = list(state["pend_h"][:, :, ix].unbind(1))
        assert state["pend_ok"][:, j].all()
        bank.commit()
    bank.seen = state["seen"]
    st = SimpleNamespace(
        bank=bank,
        cache=dict(t=cutoff, kv=cache),
        pos=c["position"][:, -1:].clone(),
        record=record[:, None],
        p=ob.p[:, -1].clone(),
        v=ob.v[:, -1].clone(),
        b=yh[:, -2].clone(),
        pred=pred,
        carry=carry,
        world=x[:, cutoff - 1].clone(),
    )
    assert np.array_equal((bank.seen[:, :, 0] >= 0).sum(1).numpy(), rows[:, 1])
    if audit:
        parity(m, frames, st)
    return st


def parity(m, frames, st):
    assert len(st.p) == 1
    den = m.denoiser
    bank = M.PlaceStream(den.place, 1, C.CPU)
    length = sum(len(c["first"][0]) for c, *_ in frames)
    cache = den.new_cache()
    cache["t"] = st.cache["t"] - length
    final = []
    hk = den.blocks[-1].register_forward_hook(lambda _, i, o: final.append(o[0][:, 0].clone()))
    for c, x, b, ri in frames:
        for j in range(len(c["first"][0])):
            t = slice(j, j + 1)
            pos = c["position"][:, t]
            fix = c["fixation"][:, t]
            bank.read(pos, c["ts"][:, t], c["episode"][:, t], fix)
            inp = tuple(z[:, t] for z in x)
            cache = M.context_pass(
                den,
                inp,
                c["prev_action"][:, t],
                (b[:, t], ri[:, t]),
                fix,
                cache,
                m.cfg,
                prepared=inp,
                place=bank,
                pos=pos,
            )
    hk.remove()

    def check(a, b):
        return float((a - b).square().mean().sqrt() / a.square().mean().sqrt().clamp_min(1e-8))

    p = dict(
        store=check(bank.W, st.bank.W),
        prec=check(bank.P, st.bank.P),
        world=check(final[-1], st.world),
        kv=max(check(x, y) for a, b in zip(cache["kv"], st.cache["kv"]) for x, y in zip(a, b)),
    )
    for j in range(6):
        for z in (bank, st.bank):
            z.read(
                st.pos,
                torch.full((1, 1), length + j),
                torch.ones((1, 1), dtype=torch.long),
                c["fixation"][:, -1:],
            )
        p[f"next_{j}"] = max(check(x, y) for x, y in zip(bank.values, st.bank.values))
    log("replay", p)
    assert max(p.values()) < 0.001
    dump("parity", p)


def restore(m, filename):
    d = torch.load(filename, weights_only=False, map_location="cpu")
    state = SimpleNamespace(**d["values"])
    bank = M.PlaceStream(m.denoiser.place, len(state.p), C.CPU)
    for k, v in d["bank"].items():
        setattr(bank, k, v)
    state.bank = bank
    return state, d["take"]


@torch.no_grad()
def run(smoke):
    d = C.Data()
    m, _, _ = C.make()
    panel = roots(d)
    if smoke:
        burn(m, d, panel[:1], 91234, True)
        return
    for j, take in enumerate(panel[:, 1].argsort().reshape(-1, 4)):
        guard()
        name = OUT / f"prefix{j:03d}.pt"
        if name.exists():
            continue
        tic = time.monotonic()
        s = burn(m, d, panel[take], 91234 + 5000 * j)
        obj = dict(
            values={k: v for k, v in vars(s).items() if k != "bank"},
            bank={k: getattr(s.bank, k) for k in ("uid", "P", "W", "pending", "seen")},
            take=take,
        )
        torch.save(obj, name.with_suffix(".tmp"))
        name.with_suffix(".tmp").replace(name)
        log(j, panel[take, 1].max(), round(time.monotonic() - tic, 2))


if __name__ == "__main__":
    run("--smoke" in sys.argv)
