"""Locate the loss of an earlier fact after delivery. All interventions are offline, after training."""

import numpy as np
import torch
import time
import sys
from beliefs import E, R, M, MM, T, DEV, load, temporal, RUN, ROOT, ARMS
from archive import DATA, HISTORY


def donors():
    led = dict(np.load(HISTORY / "run" / "logged0.npz"))
    ids = led["time"][:, ::4]
    p = np.load(DATA / "0_p.npy", mmap_mode="r")
    v = np.load(DATA / "0_v.npy", mmap_mode="r")[np.arange(24)[:, None], ids].astype(float).reshape(-1, 8)
    bank = {}
    for slot, key in [(64, "food"), (65, "raw")]:
        d = led[key][:, ::4].reshape(-1)
        x = p[np.arange(24)[:, None], ids, slot].reshape(-1, 16)
        assert len(np.unique(d)) == 10
        for k in range(10):
            bank[slot, k] = (v[d == k], x[d == k])
    return bank


def alter(x, exp, case, ev, bank, lab):
    src = case["source"]
    t = case["t"]
    slot = case["slot"]
    before = int(lab["food" if slot == 64 else "raw"][x.world % 24, ev["source"]])
    alt = min(9, before + ev["alt"])
    obs = min(9, before + ev["law"])
    assert alt != obs and case["law"] == ev["law"]
    value = exp.val[src].clone()
    begin = MM.OBS + slot * 16
    v, p = bank[slot, alt]
    row = np.square(v - x.raw["v"][src + 1].astype(float)).sum(1).argmin()
    value[begin : begin + 16] = torch.tensor(p[row], device=DEV)
    # Whole-transition negative control. Other earlier-life DOs, deliberately unrelated to the particular event.
    age = x.z["life"]
    rows = np.where(
        (age[:-1] < age[t]) & ~x.z["first"][1:] & (x.z["act"][:-1] == 5) & (np.arange(len(age) - 1) != src)
    )[0]
    assert len(rows)
    wrong = np.random.default_rng(81283 + x.world * 50000 + t).choice(rows)
    assert exp.ok[wrong] and wrong + 1 < t
    both = torch.stack([exp.val[src], value, exp.val[wrong]])
    return both, dict(
        gazed=bool(x.look[src + 1, slot]),
        source_before=before,
        source_after=obs,
        source_alt=alt,
        wrong=int(wrong),
    )


@torch.no_grad()
def cache(m, x, exp):
    b = m.belief
    carry = b.initial(1, DEV)
    record = m.record.zero(1, DEV)
    first = torch.tensor(x.z["first"], device=DEV)
    act = torch.tensor(x.z["act"], device=DEV).long()
    rew = torch.tensor(x.z["reward"], device=DEV)
    done = torch.tensor(x.z["done"], device=DEV)
    blocks = []
    for start in range(0, x.n, 256):
        with T.autocast(DEV, m.cfg):
            t = torch.arange(start, min(start + 256, x.n), device=DEV)
            f = first[t][None]
            seq = f.long().cumsum(1).repeat_interleave(2, dim=1)
            P = M.Percept(x.p[t][None].float(), x.g[t][None].float(), x.v[t][None].float(), x.fix[t][None])
            _, rs = m.record.scan(P.p, f, record)
            record = rs[:, -1].clone()
            xx = b.tokens(b.percept_embed(P, rs), rew[t][None], done[t][None], act[t][None])
            lo, lower = temporal(b, xx, carry, seq, range(3))
            s = MM.store_context(b, [exp], t[None], torch.ones_like(f))
            res = b.read(lo, xx, s)
            blocks.append((carry, seq, lo, res))
            out, higher = temporal(b, lo + res, carry, seq, range(3, 6))
            carry = lower + higher
            y = b.final_norm(out)[0, 1::2].float()
            good = torch.where(~first[(t + 1).clamp(max=x.n - 1)] & (t < x.n - 1))[0]
            diff = x.bp[t[good] + 1] - y[good]
            if diff.abs().max() > 0:
                print("raw pass", start, float(diff.abs().max()), float(diff.square().mean().sqrt()))
            x.replayed[t[good] + 1] = y[good]
    return blocks


@torch.no_grad()
def replay_upper(bt, blocks, start, t, forced=None):
    lo = start // 256
    hi = t // 256
    st = blocks[lo][0]
    for block in range(lo, hi + 1):
        _, seq, x, r = blocks[block]
        z = r.clone()
        a = max(0, start - 256 * block)
        j = min(t + 1 - 256 * block, z.shape[1] // 2)
        z[:, 2 * a : 2 * j] = 0.0
        if block == lo and forced is not None:
            z[:, 2 * a] = forced
        nxt, higher = temporal(bt, x + z, st, seq, range(3, 6))
        st = st[:3] + higher
    return bt.final_norm(nxt)[0, 2 * (t % 256) : 2 * (t % 256) + 2].float()


@torch.no_grad()
def at_interaction(m, x, exp, case, ev, bank, lab, blocks):
    t = case["t"]
    raw, stats = alter(x, exp, case, ev, bank, lab)
    b = m.belief
    lo = blocks[t // 256][2][0, 2 * (t % 256)]
    prev = blocks[t // 256][3][0, 2 * (t % 256)]
    with T.autocast(DEV, m.cfg):
        # Exactly directing a unit coefficient to a source, independently of any softmax fallback.
        v = b.read.v(raw)
        res = b.read.out(v).to(lo.dtype)
        out = [replay_upper(b, blocks, t, t, kind) for kind in [prev, *res, None]]
        assert torch.equal(out[0][1], x.replayed[t + 1])
        earlier = t - 8
        if earlier >= int(x.d["first"][t]):
            delay = [replay_upper(b, blocks, earlier, t, kind) for kind in [None, res[0], res[1]]]
        else:
            delay = [torch.full_like(out[0], torch.nan)] * 3

    def rel(a, b):
        return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1.0e-8))

    for k, vv in [("value", v), ("residual", res)]:
        stats[k + "_alter"] = rel(vv[1], vv[0])
        stats[k + "_wrong"] = rel(vv[2], vv[0])
    stats["stream_change"] = rel(lo + res[0], lo + prev)
    stats["stream_alter"] = rel(lo + res[1], lo + res[0])
    for i, key in enumerate(["percept", "next"]):
        for j, label in enumerate(["on", "force", "alter", "wrong", "none"]):
            if j:
                stats[key + "_" + label] = rel(out[j][i], out[0][i])
        stats[key + "_counter_only"] = rel(out[2][i], out[1][i])
        stats[key + "_after8"] = rel(delay[1][i], delay[0][i])
        stats[key + "_counter_after8"] = rel(delay[2][i], delay[1][i])
    return torch.stack([row[1] for row in out + delay]), stats


def judge(m, h, x, case, switch, summaries, old, row, smoke):
    target = case["t"] + 1
    slot = case["slot"]
    f = R.memory(x, [target])
    ctx = R.context(m, x, f.t, True, 1120000 + x.world * 50)
    noise = E.S.randoms([target], x.world, 4)
    truth = x.p[target, slot].float()

    def forecast(bp, draws):
        G = E.S.expand(f, draws)
        C = E.S.multiply(ctx, draws)
        C["bp"] = bp.view(1, 1, -1).expand(draws, 1, -1)
        with T.autocast(DEV, m.cfg):
            h.inputs(G)
            p, _ = R.predict(m, C, G, h, tuple(z[:draws] for z in noise), steps=4)
        return p[:, slot]

    switch = switch - switch[0] + x.bp[target]
    bp = switch[0].clone().requires_grad_()
    guess = forecast(bp, 1)
    g = torch.autograd.grad((guess[0] - truth).square().mean(), bp)[0]
    assert torch.isfinite(g).all() and g.norm() > 0
    with torch.no_grad():
        q = bp.detach()
        radius = (switch[1] - q).norm()
        delta = switch[1] - q
        rng = torch.Generator(device=DEV).manual_seed(57813 + x.world * 10000 + target)
        rnd = torch.randn(q.shape, generator=rng, device=DEV)
        rand = rnd / rnd.norm()
        unit = -g / g.norm()
        stats = dict(
            grad=float(g.norm()),
            radius=float(radius),
            alignment=float(torch.dot(unit, delta) / radius.clamp_min(1.0e-8)),
            aligned_alter=float(
                torch.dot(unit, switch[1] - switch[2]) / (switch[1] - switch[2]).norm().clamp_min(1.0e-8)
            ),
        )
        tests = dict(zip(["on", "force", "alter", "wrong", "none"], switch[:5]))
        tests.update(
            prior_off=summaries[ARMS.index("prior_off"), target],
            rotate=summaries[ARMS.index("rotate"), target],
        )
        # Hold the previous eight physical states exactly fixed here, including for the contrast with the changed prior.
        tests.update(
            aim=q + unit * radius,
            random=q + rand * radius,
            aim10=q + unit * q.norm() * 0.10,
            random10=q + rand * q.norm() * 0.10,
        )
        out = torch.stack([forecast(v, 4) for v in tests.values()])
        expected = old["c_counter"][:, row, list(old["c_arms"]).index("world_on"), slot - 64]
        stats["baseline_maxerr"] = float(abs(out[0].cpu() - torch.tensor(expected)).max())
        stats["force_maxerr"] = float(
            abs(
                out[1].cpu()
                - torch.tensor(old["c_counter"][:, row, list(old["c_arms"]).index("world_force"), slot - 64])
            ).max()
        )
        if stats["baseline_maxerr"] >= 0.00001:
            print("sampler diff", stats["baseline_maxerr"])
        assert stats["baseline_maxerr"] < 0.05
        return out.cpu().numpy(), stats, list(tests)


def main():
    m, h, _, _, _, _ = load()
    table = np.load(ROOT / "counters.npz")
    worlds = np.unique(table["world"])[:8]
    bank = donors()
    start = time.monotonic()
    smoke = "--smoke" in sys.argv
    for w in worlds:
        dest = RUN / f"destination{w}.npz"
        if dest.exists() and not smoke:
            continue
        old = dict(np.load(E.OUT / f"test_{w}.npz"))
        x = R.device(R.data(int(w)))
        x.model = m
        bp = torch.tensor(np.load(RUN / f"bp{w}.npy"), device=DEV)
        x.bp = bp[0]
        exp = MM.Experience(x, x.z)
        x.replayed = x.bp.clone()
        blocks = cache(m, x, exp)
        raw_rms = float((x.replayed - x.bp).square().mean().sqrt())
        print("check", w, raw_rms, flush=True)
        assert raw_rms < 0.02
        logs = []
        arrays = []
        g = w // 24
        evs = [r for r in E.LAWS["batches"][str(g)]["strict"] if r["world"] == w]
        lab = dict(np.load(HISTORY / "run" / f"logged{g}.npz"))
        cases = E.cases(w)
        for j, case in enumerate(cases[: 2 if smoke else 16]):
            assert old["c_t"][j] == case["t"] and old["c_source"][j] == case["source"]
            values, r = at_interaction(m, x, exp, case, evs[j], bank, lab, blocks)
            y, z, names = judge(m, h, x, case, values, bp, old, j, smoke)
            logs.append(dict(**case, **r, **z, world=int(w), raw_rms=raw_rms))
            arrays.append(y)
        res = {key: np.array([row[key] for row in logs]) for key in logs[0]}
        res.update(
            pred=np.stack(arrays),
            arms=names,
            truth=old["c_truth"][: len(logs)][np.arange(len(logs)), res["slot"] - 64],
        )
        print(
            w,
            len(logs),
            round(time.monotonic() - start, 2),
            res["baseline_maxerr"].max(),
            res["force_maxerr"].max(),
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
        if smoke:
            break
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **res)
        tmp.replace(dest)
        del bp, blocks, exp, x


if __name__ == "__main__":
    main()
