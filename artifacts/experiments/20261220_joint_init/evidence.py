"""Full-lifetime replay of the actual AP1 belief. Targets selected only to grade what survives."""

from pathlib import Path
import json, sys, time
import numpy as np, torch
from saccade import model as M, train as T

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
P = ROOT.parent
CK = P.parent / "saccade_ap1/p1_world1/ckpt_10.pt"
sys.path[:0] = [str(P / "20261219_phase4"), str(P / "20261219_belief_audit")]
from fresh import gpu_check
import payload as old

DEV = torch.device("cuda")


def at(x):
    return torch.tensor(np.array(x), device=DEV)


def gen(n):
    return torch.Generator(device=DEV).manual_seed(n)


@torch.no_grad()
def batch(m, g, smoke):
    z = dict(np.load(old.DATA / f"meta{g}.npz"))
    lab = old.label(g)
    if g >= 9:
        events = json.loads((old.HISTORY / "laws.json").read_text())["batches"][str(g)]["strict"]
        ev = [(r["world"] % 24, r["source"], r["tag"]) for r in events]
    else:
        ev = [(l, t, q) for q in ["drink", "cow", "plant"] for l, t in zip(*np.where(lab[q] & ~lab["dead"]))]
    lane, step, kind = map(np.array, zip(*ev))
    t = lab["time"][lane, step]
    before = np.where(kind == "drink", lab["raw"][lane, step], lab["food"][lane, step])
    rise = np.where(kind == "drink", lab["d"][lane, step], lab["f"][lane, step])
    assert (z["act"][lane, t] == 5).all() and not z["first"][lane, t + 1].any()
    y = np.c_[before, before + rise]
    # Paired random non-reset transitions to check expected prediction error independently of event selection.
    rng = np.random.default_rng(26673 + g)
    ii, jj = np.where(z["valid"][:, :-1] & z["valid"][:, 1:] & ~z["first"][:, 1:])
    ix = rng.choice(len(ii), size=1200, replace=False)
    qlane = np.r_[lane, ii[ix]]
    times = np.r_[t, jj[ix]]
    x = {k: np.load(old.DATA / f"{g}_{k}.npy", mmap_mode="r") for k in ["p", "v", "g", "fix", "bp"]}
    post = np.empty((*x["bp"].shape[:2], 256), "f2")
    pri = np.empty_like(post)
    stored = np.empty_like(post)
    fore = np.empty((len(times), 81, 16), "f2")
    err = []
    diffs = []
    batch = 4
    for a in range(0, 24, batch):
        indices = np.flatnonzero((qlane >= a) & (qlane < a + batch))
        if smoke:
            indices = indices[:12]
        if not len(indices):
            continue
        last = int(times[indices].max()) + 2
        b = m.belief
        carry = b.initial(batch, DEV)
        record = m.record.zero(batch, DEV)
        pending = torch.zeros(batch, 256, device=DEV)
        for lo in range(0, last, 128):
            end = min(lo + 128, last)
            idx = slice(a, a + batch), slice(lo, end)
            ob = M.Percept(*[at(x[k][idx]).float() for k in ("p", "g", "v")], at(x["fix"][idx]).long())
            f = at(z["first"][idx])
            act = at(z["act"][idx]).long()
            with T.autocast(DEV, m.cfg):
                early, after = m.record.scan(ob.p, f, record)
                record = after[:, -1].clone()
                inp = b.tokens(
                    b.percept_embed(ob, after), at(z["reward"][idx]).float(), at(z["done"][idx]), act
                )
                output, carry = b(inp, carry, f.long().cumsum(1).repeat_interleave(2, 1))
                pred = torch.cat([pending[:, None], output[:, 1::2][:, :-1].float()], 1) * (~f[..., None])
                pending = output[:, -1].float().clone()
                post[idx] = output[:, ::2].half().cpu().numpy()
                pri[idx] = pred.half().cpu().numpy()
                stored[idx] = at(x["bp"][idx]).half().cpu().numpy()
                valid = at(z["valid"][idx])
                err.append(float((pred - at(x["bp"][idx]).float())[valid].square().mean()))
            select = indices[(times[indices] + 1 >= lo) & (times[indices] + 1 < end)]
            if len(select):
                for take in np.array_split(select, max(1, (len(select) + 19) // 20)):
                    target = times[take] + 1
                    rows = qlane[take]
                    later = np.maximum.accumulate(
                        np.where(z["first"][a : a + batch], np.arange(z["first"].shape[1]), 0), axis=1
                    )
                    ts = target[:, None] + np.arange(-8, 1)[None]
                    valid = ts >= later[rows - a, target][:, None]
                    sub = rows[:, None], ts.clip(min=0)
                    fixed = at(x["fix"][sub]).long()
                    prev = at(z["act"][rows[:, None], (ts - 1).clip(min=0)]).long()
                    prev = prev.masked_fill(at(z["first"][sub]), -1)
                    # Direct closed-form record at each frame before ingesting its pixels.
                    age = ts[:, :, None] - np.arange(end)[None, None, :]
                    allowed = (age >= 1) & (age <= ts[:, :, None] - later[rows - a, target][:, None, None])
                    ar = at(age).long()
                    power = (
                        m.record.b.to(torch.complex128)[None]
                        * m.record.a.to(torch.complex128)[None] ** torch.arange(end, device=DEV)[:, None]
                    )
                    power = torch.cat([power.real, power.imag], -1).float()
                    W = power[(ar - 1).clamp_min(0)] * at(allowed)[..., None]
                    X = at(x["p"][a : a + batch, :end]).float().view(batch, end, -1)
                    mat = W.transpose(2, 3).reshape(len(rows), 9 * 64, end) @ X[at(rows - a)]
                    rec = mat.view(len(rows), 9, 2, 32, 81, 16).permute(0, 1, 4, 2, 5, 3).flatten(-3)
                    diffs.append(float((rec[:, -1] - early[at(rows - a), at(target - lo)]).abs().max()))
                    with T.autocast(DEV, m.cfg):
                        seed = gen(519477 + g * 200000 + int(take[0]))
                        c = M.context_noise(tuple(at(x[k][sub]).float() for k in ["p", "g", "v"]), 0.875, seed)
                        q = tuple(torch.randn(o.shape, device=DEV, generator=seed) for o in c)
                        codes = (
                            torch.full_like(prev, M.shortcut_code(7, 3, 8)),
                            torch.full_like(prev, M.shortcut_code(0, 2, 8)),
                        )
                        memory = (b.memory(at(pri[sub]).float()), rec)

                        def estimate(obs):
                            return m.denoiser.estimate(
                                obs,
                                q,
                                codes,
                                prev,
                                memory,
                                fixed,
                                at(z["life"][sub]).long(),
                                at(valid),
                                pos=at(z["position"][sub]).long(),
                            )[0][:, -1].float()

                        val = estimate(c)
                        if lo == 0 or smoke:
                            bad = tuple(v.clone() for v in c)
                            for v in bad:
                                v[:, -1].fill_(2.0)
                            assert torch.equal(val, estimate(bad))
                        fore[take] = val.half().cpu().numpy()
            del early, after
        if smoke:
            print("smoke", len(indices), max(diffs), float(np.sqrt(np.mean(err))), flush=True)
            return
    pick = qlane, times
    arrival = qlane, times + 1
    assert np.isfinite(fore).all()
    print(
        "completed",
        g,
        len(t),
        float(np.sqrt(np.mean(err))),
        max(diffs),
        int(torch.cuda.max_memory_allocated() / 2**20),
        flush=True,
    )
    assert np.sqrt(np.mean(err)) < 0.04 and max(diffs) < 0.02
    np.savez(
        RUN / f"obs{g}.npz",
        world=qlane + 24 * g,
        time=times,
        prior=pri[arrival],
        recorded=stored[arrival],
        post=post[arrival],
        orig=post[pick],
        origin_prior=pri[pick],
        response=x["p"][arrival],
        initial=x["p"][pick],
        forecast=fore,
        truth=y,
        tag=kind,
        rms=np.sqrt(np.mean(err)),
        maxrec=max(diffs),
    )


def run():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.63)
    ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
    m = M.M0(ck["cfg"]).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    m.cuda()
    t = time.monotonic()
    for g in (9, 10, 11, 12, 0, 1, 2, 3, 5, 6, 7, 8):
        if (RUN / f"obs{g}.npz").exists():
            continue
        gpu_check()
        batch(m, g, "--smoke" in sys.argv)
        if "--smoke" in sys.argv:
            break
        print(g, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    run()
