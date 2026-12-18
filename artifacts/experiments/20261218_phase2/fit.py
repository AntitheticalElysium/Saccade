"""End-to-end gradients from AP1's real physical prediction through the four reads. No world updates."""

from reader import (
    torch,
    np,
    T,
    ROOT,
    RUN,
    DEV,
    SEEDS,
    base,
    data,
    device,
    Head,
    context,
    recall_count,
    memory,
    random_noise,
    predict,
)
from cohorts import train_rows
import json
import time
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor


def packs(x, ts, retro, limit=165000, size=8):
    counts = recall_count(x, ts, retro).sum(1)
    begin = 0
    cnt = 0
    for j, v in enumerate(counts):
        if j - begin >= size or (j > begin and cnt + v > limit):
            yield ts[begin:j]
            cnt = 0
            begin = j
        cnt += v
    if begin < len(ts):
        yield ts[begin:]


def runstep(x, ts, role, gen, nets, denom=16):
    f = memory(x, ts, role == 2)
    m = x.model
    ctx = context(m, x, f.t, role == 0, gen)
    noise = random_noise(len(ts), gen + 110017)
    loss = []
    mask = torch.as_tensor(x.allowed[ts], device=DEV).float()
    assert (mask.sum(1) > 0).all()
    for h in nets:
        with T.autocast(DEV, m.cfg):
            h.inputs(f)
            pred, _ = predict(m, ctx, f, h, noise)
        mse = (pred - x.p[f.t].float()).square().mean(-1)
        target = (mse * mask).sum(1) / mask.sum(1)
        (target.sum() / denom).backward()
        loss.append(target.sum().detach())
        del pred, mse, target
        f.start = None
        f.blend = []
        f.match = None
        f.keys = None
    return torch.stack(loss)


def schedule(seed, epochs, small):
    rng = np.random.default_rng(seed + 192)
    for ep in range(epochs):
        for w in rng.permutation(96 if not small else [0, 21, 4, 17]):
            yield ep, int(w)


def training(smoke):
    m = base()
    for seed in SEEDS[:1] if smoke else SEEDS:
        if not smoke and (RUN / f"final{seed}.pt").exists():
            continue
        nets = []
        for mode in ["refine", "parallel"]:
            torch.manual_seed(seed)
            nets.append(Head(mode).to(DEV))
        params = [list(n.parameters()) for n in nets]
        opt = [torch.optim.AdamW(p, lr=0.002, weight_decay=0.002, fused=True) for p in params]
        nstep = 0
        tic = time.monotonic()
        steps = list(schedule(seed, 2, smoke))
        log = []
        digest = hashlib.sha256()
        with ThreadPoolExecutor(1) as executor:
            nxt = executor.submit(data, steps[0][1])
            for k, (ep, w) in enumerate(steps):
                x = nxt.result()
                if k + 1 < len(steps):
                    nxt = executor.submit(data, steps[k + 1][1])
                device(x)
                x.model = m
                sel, order, _ = train_rows(
                    x.z, x.d, x.raw["p"], 183650 + w + ep * 2901 + (seed - SEEDS[0]) * 11335
                )
                sel = sel[order]
                digest.update(sel.tobytes())
                accum = torch.zeros((3, len(nets)), device=DEV)
                used = np.zeros(3, int)
                health = []
                for b0 in range(0, 96, 16):
                    rate = (
                        0.002
                        * min((1 + nstep) / 60, 1.0)
                        * (0.55 + 0.45 * np.cos(np.pi * max(nstep - 60, 0) / 1092))
                    )
                    for o in opt:
                        o.zero_grad(set_to_none=True)
                        o.param_groups[0]["lr"] = rate
                    for r, offset in enumerate([0, 8, 12]):
                        ids = sel[b0 + offset : b0 + [8, 12, 16][r]]
                        for j, sub in enumerate(packs(x, ids, r == 2)):
                            accum[r] += runstep(
                                x, sub, r, 5000000 + seed * 100000 + nstep * 100 + r * 25 + j, nets
                            )
                        used[r] += len(ids)
                    norms = []
                    for p, o in zip(params, opt):
                        norm = torch.nn.utils.clip_grad_norm_(p, 1.0, error_if_nonfinite=True)
                        norms.append(float(norm))
                        o.step()
                    health.append(norms)
                    nstep += 1
                    if smoke and nstep == 1:
                        assert all(
                            p.grad is not None and torch.isfinite(p.grad).all() for ps in params for p in ps
                        )
                losses = accum.cpu().numpy() / used[:, None]
                row = dict(
                    world=w,
                    epoch=ep,
                    step=nstep,
                    grad=health,
                    mean=losses.tolist(),
                    seconds=time.monotonic() - tic,
                    peak=int(torch.cuda.max_memory_allocated() / 2**20),
                )
                log.append(row)
                del x
                if smoke or k % 8 == 0 or k == len(steps) - 1:
                    print(
                        seed,
                        k,
                        w,
                        nstep,
                        round(row["seconds"], 2),
                        row["peak"],
                        np.round(losses.flatten(), 4),
                        flush=True,
                    )
                if not smoke and (k + 1) % 32 == 0:
                    tmp = RUN / f"chunk_{seed}.tmp"
                    torch.save(
                        dict(
                            nets=[n.state_dict() for n in nets],
                            seed=seed,
                            step=nstep,
                            optim=[o.state_dict() for o in opt],
                        ),
                        tmp,
                    )
                    tmp.replace(RUN / f"chunk_{seed}_at{nstep}.pt")
                if smoke and k >= 1:
                    return
        assert nstep == 1152
        (ROOT / f"train_{seed}.json").write_text(
            json.dumps(
                dict(
                    seed=seed,
                    updates=nstep,
                    exposure=digest.hexdigest(),
                    params=sum(t.numel() for t in params[0]),
                    log=log,
                ),
                allow_nan=False,
            )
            + "\n"
        )
        torch.save(
            dict(refine=nets[0].state_dict(), parallel=nets[1].state_dict(), nstep=nstep),
            RUN / f"final{seed}.pt",
        )


if __name__ == "__main__":
    training("--smoke" in sys.argv)
