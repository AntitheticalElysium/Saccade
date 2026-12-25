"""Frozen AP1. Isolate transfer of recalled experience through just the last witnessed write."""

from pathlib import Path
from importlib import import_module
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PRE = "artifacts.experiments.20261217_phase1_evidence."
C = import_module(PRE + "common")
A = import_module(PRE + "capture")
D = import_module(PRE + "draw")
S = import_module(PRE + "separate")
M = C.M
dev = C.DEV
SEED = 18260302
N = 16
ARMS = [
    "full_factual",
    "full_old",
    "full_updated",
    "full_empty",
    "only_factual",
    "only_old",
    "only_updated",
    "only_empty",
    "direct_old",
    "direct_updated",
    "repeat",
]


def init():
    torch.cuda.set_per_process_memory_fraction(0.55)
    ck = torch.load(C.CK, map_location="cpu", mmap=True, weights_only=False)
    m = M.M0(ck["cfg"]).to(dev)
    m.load_state_dict(ck["model"])
    coef = torch.load(C.READ / "coef.pt", map_location="cpu", weights_only=False)["coef"].tolist()
    C.R.install(m, coef)
    m.eval().requires_grad_(False)
    return m, C.reader(dev)


def gen(i):
    return torch.Generator(device=dev).manual_seed(int(i))


def records(m, enc, end):
    # Only the fixed short sensory record is reconstructed here. No imagined observation.
    obs = enc["p"][:end].to(dev)
    state = m.record.zero(1, dev)
    chunks = []
    for i in range(0, end, 128):
        p = obs[None, i : i + 128]
        before, after = m.record.scan(
            m.record.input(p), torch.zeros(p.shape[:2], device=dev, dtype=torch.bool), state
        )
        chunks.append(before[0].half())
        state = after[:, -1].clone()
        del before, after
    return torch.cat(chunks)


def prefix(mem, t, k, v, w):
    # Sufficient statistics through t-5, before the first reconstructed frame.
    n = max(0, t - 4)
    if n == 0:
        return torch.eye(256, dtype=torch.double, device=dev).repeat(4, 1, 1) / mem.lam, torch.stack(
            [b.W2_0 for b in mem.stores]
        )
    a = k[:n].transpose(0, 1).double()
    z = a * w[:n].T.double()[:, :, None]
    u = a.transpose(1, 2) @ z
    u.diagonal(dim1=-2, dim2=-1).add_(mem.lam)
    P = torch.cholesky_inverse(torch.linalg.cholesky(u))
    prior = torch.stack([b.W2_0 for b in mem.stores])
    W = prior @ (mem.lam * P).float() + v[:n].transpose(0, 1).transpose(1, 2) @ (z @ P).float()
    return P, W


def observation(m, enc, t, record):
    obs = tuple(enc[name][None, t : t + 1].to(dev).float() for name in ["p", "g", "v"])
    c = enc["prev_action"][None, t : t + 1].to(dev)
    b = enc["bp"][None, t : t + 1].to(dev).float()
    return obs, c, (m.belief.memory(b), record[None, t : t + 1].float()), enc["fix"][None, t : t + 1].to(dev)


def reencode(m, e, s, slot, enc, k, v, w, record, past, latest):
    mem = m.denoiser.place
    pos = enc["pos"].to(dev)
    bank = M.PlaceStream(mem, 1, dev)
    start = max(0, s - 8)
    P, W = prefix(mem, start, k, v, w)
    bank.P, bank.W = P[None], W[None]
    uid = torch.ones((1, 1), device=dev, dtype=torch.long)
    bank.uid = uid[:, 0]
    ts = torch.arange(start, device=dev)
    bank.seen = torch.cat([torch.ones_like(ts)[:, None], ts[:, None], pos[:start]], dim=1)[None]
    cache = m.denoiser.new_cache()
    cache["t"] = start
    for t in range(start, s + 1):
        clock = torch.full_like(uid, t)
        p = pos[None, t : t + 1]
        if t > start and t >= 5:
            leave = [
                (k[t - 5, b][None, None], v[t - 5, b][None, None], w[t - 5, b][None, None]) for b in range(4)
            ]
            bank.pending = [(leave, uid)] + [None] * 4
        else:
            bank.pending = []
        obs, cmd, prior, fix = observation(m, enc, t, record)
        with C.T.autocast(dev, m.cfg):
            bank.read(p, clock, uid, fix)
        if t == s:
            break
        # Only the temporal cache is recomputed. Advance the bank using the factual tape above.
        tau = m.cfg["edm"]["shortcut"]["context_signal"]
        code = torch.full_like(uid, M.shortcut_code(tau, m.denoiser.k_max.bit_length() - 1, m.denoiser.k_max))
        noisy = M.context_noise(obs, tau / m.denoiser.k_max, gen(SEED + e * 4000 + t))
        with C.T.autocast(dev, m.cfg):
            _, new = m.denoiser.step(noisy, code, cmd, prior, fix, cache, place=bank, pos=p)
            cache = m.denoiser.commit(cache, new)
        bank.seen = torch.cat([bank.seen, torch.cat([uid[..., None], clock[..., None], p], -1)], 1)
    assert int(cache["t"]) == s
    assert bank.seen.shape[1] == s
    _, aa = mem.route(bank.seen, uid, clock, p, torch.ones_like(uid, dtype=torch.bool))
    supported = int(aa is not None and (aa.dst == slot).any())
    # Check the precision against all eligible columns. No samples after s-5 included.
    n = s - 4
    a = k[:n].transpose(0, 1).double()
    z = a * w[:n].T.double()[:, :, None]
    u = a.transpose(1, 2) @ z
    u.diagonal(dim1=-2, dim2=-1).add_(mem.lam)
    err = (u @ bank.P[0] - torch.eye(256, device=dev)).abs().max().item()
    assert err < 1e-4, err
    width = 5

    def ext(x):
        return x.expand(width, *x.shape[1:]).contiguous()

    test = C.RR.initial_bank(m, ext(p), ext(clock), ext(uid), ext(fix))
    for j in range(4):
        u = test.values[j].view(width, 82, 16)
        none = u[0, slot].clone()
        u.copy_(ext(bank.values[j]).reshape(width, 82, 16))
        u[1, slot] = past[j]
        u[2, slot] = latest[j]
        u[3, slot] = none
    xx = M.context_noise(
        obs, m.cfg["edm"]["shortcut"]["context_signal"] / m.denoiser.k_max, gen(SEED + e * 4000 + s)
    )
    with C.T.autocast(dev, m.cfg):
        M.context_pass(
            m.denoiser,
            tuple(map(ext, obs)),
            ext(cmd),
            tuple(map(ext, prior)),
            ext(fix),
            D.repeat_cache(cache, width),
            m.cfg,
            prepared=tuple(map(ext, xx)),
            place=test,
            pos=ext(p),
        )
    _, values, weights = [torch.stack(b, 1).squeeze(2) for b in zip(*test.pending[0][0])]
    assert torch.isfinite(values).all()
    assert torch.equal(values[0], values[4])
    assert torch.equal(values[0:1, 0].expand_as(values[:, 0]), values[:, 0])
    return values[:4].reshape(4, 4, 82, 16)[:, :, slot], supported, err


def leverage(snap, slot, source, enc, k, w, s, t, lam):
    # Isolate transfer from a single real sighting to the single slot in the aligned C read.
    r = snap["route"]
    candidates = np.flatnonzero(r["dst"].numpy() == slot) if r else []
    if not len(candidates):
        assert not (enc["pos"][: t - 4] == enc["pos"][t]).all(1).any()
        return torch.zeros(4, device=dev), 0.0, 0.0
    src = r["src"].numpy()[candidates]
    tt = t - np.rint(np.exp(r["feat"].numpy()[candidates, 1])).astype(int)
    match = (enc["pos"][tt] == enc["pos"][s]).all(1).numpy()
    assert (match == (src == source)).all() and match.sum() <= 1
    alpha = float(r["alpha"].numpy()[candidates][match].sum())
    q = k[s].double()
    P = snap["P"].to(dev)
    pk = (P @ q[:, :, None]).squeeze(-1)
    u = (w[s] * (q * pk).sum(-1)) * alpha
    # Independent normal-equation solve at query C.
    ks = k[: t - 4].transpose(0, 1).double()
    gram = ks.transpose(1, 2) @ (ks * w[: t - 4].T.double()[:, :, None])
    gram.diagonal(dim1=-2, dim2=-1).add_(lam)
    solved = torch.linalg.solve(gram, q.unsqueeze(-1)).squeeze(-1)
    check = w[s] * (q * solved).sum(-1) * alpha
    err = float((u - check).abs().max())
    assert err < 1e-5 and u.max() < 1.00001 and u.min() >= 0
    return u.float(), alpha, err


def query(m, probe, snap, reads, slot, truth, old, real):
    cache, ctx = D.context(snap, m)
    b = len(ARMS)
    seed = SEED + 9000000 + int(snap["i"])
    g = gen(seed)
    noise = torch.randn(N, 1, 81, 16, device=dev, generator=g)
    light = torch.randn(N, 1, 8, device=dev, generator=g)
    pick = torch.arange(b * N, device=dev)
    result = []
    for part in pick.split(64):
        how_many = len(part)
        rp = torch.cat([part, part[:1].expand(64 - how_many)])
        idx = rp // N
        trial = rp % N
        with C.T.autocast(dev, m.cfg):
            p, v = D.draw(
                m,
                D.repeat_cache(cache, 64),
                ctx,
                reads[idx],
                noise[trial],
                light[trial],
                torch.zeros(64, device=dev, dtype=torch.bool),
                False,
            )[0]
        result.append(torch.cat([p[:how_many, slot], v[:how_many]], -1))
    x = torch.cat(result).view(b, N, 24)
    assert torch.equal(x[0], x[-1])
    logits = probe(x.half())["terr"]
    score = logits.softmax(-1)[:, :, truth]
    pred = logits.argmax(-1)
    return dict(
        hard=pred.cpu().numpy().astype("i1"),
        hit=(pred == truth).float().mean(1).cpu().numpy(),
        old_hit=(pred == old).float().mean(1).cpu().numpy(),
        soft=score.mean(1).cpu().numpy(),
        mse=(x[:, :, :16] - real).square().mean((1, 2)).cpu().numpy(),
    )


@torch.no_grad()
def run(test):
    m, probe = init()
    db = dict(np.load(C.ROOT / "paired.npz"))
    d = {k[8:]: v for k, v in db.items() if k.startswith("changed_")}
    grids = C.AM.G.episode_grids(C.cohort())
    tic = time.monotonic()
    ids = np.flatnonzero(d["last"] - d["boundary"] >= 5)
    ids = ids[np.lexsort((d["last"][ids], d["episode"][ids]))]
    if test:
        ids = ids[[0, 1, len(ids) // 2, -1, np.argmax(d["t"][ids])]]
    prior_e = None
    out = []
    for count, j in enumerate(ids):
        e, i, t, s, slot, src, truth, old = [
            int(d[k][j]) for k in ["episode", "i", "t", "last", "slot", "source", "truth", "old"]
        ]
        tag = S.trace(grids[e], t, slot)
        eligible = (tag["times"] <= s - 5) & (tag["times"] >= tag["tau"])
        r = tag["times"][eligible][-1]
        a = tag["previous"]
        assert a < r <= s - 5 and s < t - 8 and tag["sources"][s] == src
        if not count or e != prior_e:
            C.space()
            enc = A.restore(C.RUN / f"encoded_{e:04d}.pt")
            tape = A.restore(A.tape(e))
            k, v, w = [tape[key].to(dev) for key in ("k", "v", "w")]
            record = records(m, enc, int(d["last"][ids[d["episode"][ids] == e]].max()) + 1)
            prior_e = e
        snap = A.restore(A.state(i))
        assert snap["e"] == e and snap["t"] == t
        oldvec = v[a].view(4, 82, 16)[:, tag["sources"][a]]
        recent = v[r].view(4, 82, 16)[:, tag["sources"][r]]
        values, ready, err = reencode(m, e, s, src, enc, k, v, w, record, oldvec, recent)
        wt, alpha, err2 = leverage(snap, slot, src, enc, k, w, s, t, m.denoiser.place.lam)
        baseline = snap["read"].to(dev)
        edited = baseline[:, slot] + wt[None, :, None] * (values - values[0:1])
        newreads = baseline[None].repeat(len(ARMS), 1, 1, 1)
        newreads[:-1, :, slot] = torch.cat([edited, values, oldvec[None], recent[None]], 0)
        assert torch.equal(newreads[0], newreads[-1])
        delta = (values[2] - values[1]).norm(dim=1)
        local = delta / values[0].norm(dim=1).clamp_min(1e-8)
        query_data = query(m, probe, snap, newreads, slot, truth, old, enc["p"][t, slot].float().to(dev))
        out.append(
            dict(
                j=j,
                e=e,
                slot=slot,
                i=i,
                a=a,
                r=r,
                s=s,
                t=t,
                truth=truth,
                old=old,
                available=ready,
                alpha=alpha,
                peak=err,
                check=err2,
                second=d["second"][j],
                probe_source=d["probe_last_sensor"][j],
                probe_target=d["probe_actual"][j],
                weight=wt.cpu().numpy(),
                change=local.cpu().numpy(),
                delta=delta.cpu().numpy(),
                finaldelta=(wt * delta).cpu().numpy(),
                **query_data,
            )
        )
        if count % 40 == 0 or test:
            print(
                count + 1,
                len(ids),
                round(time.monotonic() - tic, 2),
                round(torch.cuda.max_memory_allocated() / 2**20, 1),
                flush=True,
            )
    print("completed", len(ids), round(time.monotonic() - tic, 2))
    np.savez_compressed(
        ROOT / ("run/smoke.npz" if test else "paired.npz"),
        arms=ARMS,
        **{key: np.stack([z[key] for z in out]) for key in out[0]},
    )


if __name__ == "__main__":
    run("--test" in sys.argv)
