"""Phase 2's training loop (as in the capability reader) for this run's five readers. Present and cold-present
requests are identical for all arms. Rehearsal requests go only to the two positive-control arms, with the
belief held just before the requested step reinstated through the denoiser's normal belief input.
--check runs Phase 2's own readers through this loop for the first world (Phase 2's rehearsal condition)."""

import request_heads as RH  # sets paths and the data folder
import fit as P2  # Phase 2 fit.py
from reader import torch, np, T, DEV, base, data, device, Head, context, memory, random_noise, predict
from cohorts import train_rows
import json
import time
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor


def runstep(x, ts, role, gen, nets, check, denom=16):
    f = memory(x, ts, role == 2)
    m = x.model
    ctx = context(m, x, f.t, role == 0, gen)
    if role == 2 and not check:
        ctx["bp"] = x.bp[f.t, None].float()
    noise = random_noise(len(ts), gen + 110017)
    mask = torch.as_tensor(x.allowed[ts], device=DEV).float()
    assert (mask.sum(1) > 0).all()
    loss = []
    for h in nets:
        with T.autocast(DEV, m.cfg):
            h.inputs(f)
            pred, _ = predict(m, ctx, f, h, noise)
        mse = (pred - x.p[f.t].float()).square().mean(-1)
        target = (mse * mask).sum(1) / mask.sum(1)
        (target.sum() / denom).backward()
        loss.append(target.sum().detach())
        del pred, mse, target
        f.start, f.blend, f.match, f.keys = None, [], None, None
    return torch.stack(loss)


def training(check):
    m = base()
    RH.RUN.mkdir(exist_ok=True)
    names = ["refine", "parallel"] if check else list(RH.CFG["arms"])
    recall = [n in ("refine", "parallel") or RH.CFG["arms"][n]["rehearsal"] for n in names]
    for seed in RH.CFG["training"]["seeds"][:1] if check else RH.CFG["training"]["seeds"]:
        if not check and (RH.RUN / f"final{seed}.pt").exists():
            continue
        if check:
            nets = []
            for mode in names:
                torch.manual_seed(seed)
                nets.append(Head(mode).to(DEV))
        else:
            nets = [RH.build(n, seed) for n in names]
        params = [list(n.parameters()) for n in nets]
        opt = [torch.optim.AdamW(p, lr=0.002, weight_decay=0.002, fused=True) for p in params]
        nstep, tic, log, digest = 0, time.monotonic(), [], hashlib.sha256()
        steps = list(P2.schedule(seed, 2, False))
        with ThreadPoolExecutor(1) as executor:
            nxt = executor.submit(data, steps[0][1])
            for k, (ep, w) in enumerate(steps):
                x = nxt.result()
                if k + 1 < len(steps):
                    nxt = executor.submit(data, steps[k + 1][1])
                device(x)
                x.model = m
                sel, order, _ = train_rows(x.z, x.d, x.raw["p"], 183650 + w + ep * 2901 + (seed - 1812) * 11335)
                sel = sel[order]
                digest.update(sel.tobytes())
                accum = torch.zeros((3, len(nets)), device=DEV)
                used = np.zeros(3, int)
                health = []
                for b0 in range(0, 96, 16):
                    rate = 0.002 * min((1 + nstep) / 60, 1.0) * (0.55 + 0.45 * np.cos(np.pi * max(nstep - 60, 0) / 1092))
                    for o in opt:
                        o.zero_grad(set_to_none=True)
                        o.param_groups[0]["lr"] = rate
                    for r, offset in enumerate([0, 8, 12]):
                        ids = sel[b0 + offset : b0 + [8, 12, 16][r]]
                        group = [i for i, n in enumerate(nets) if r < 2 or recall[i]]
                        for j, sub in enumerate(P2.packs(x, ids, r == 2)):
                            accum[r, group] += runstep(x, sub, r, 5000000 + seed * 100000 + nstep * 100 + r * 25 + j,
                                                       [nets[i] for i in group], check)
                        used[r] += len(ids)
                    norms = []
                    for p, o in zip(params, opt):
                        norms.append(float(torch.nn.utils.clip_grad_norm_(p, 1.0, error_if_nonfinite=True)))
                        o.step()
                    health.append(norms)
                    nstep += 1
                    if nstep == 1:
                        for n, ps in zip(names, params):
                            bad = [i for i, p in enumerate(ps) if p.grad is None or not torch.isfinite(p.grad).all()]
                            assert not bad, (n, bad)
                losses = accum.cpu().numpy() / used[:, None]
                row = dict(world=w, epoch=ep, step=nstep, grad=health, mean=losses.tolist(),
                           seconds=time.monotonic() - tic, peak=int(torch.cuda.max_memory_allocated() / 2**20))
                log.append(row)
                del x
                print(seed, k, w, nstep, round(row["seconds"], 1), row["peak"], np.round(losses.flatten(), 4), flush=True)
                if check:
                    ref = json.loads((P2.ROOT / f"train_{seed}.json").read_text())["log"][0]
                    print("phase2 log", ref["world"], ref["step"], np.round(np.array(ref["mean"]).flatten(), 4), flush=True)
                    return
                if (k + 1) % 32 == 0:
                    tmp = RH.RUN / f"chunk_{seed}.tmp"
                    torch.save(dict(nets=[n.state_dict() for n in nets], seed=seed, step=nstep,
                                    optim=[o.state_dict() for o in opt]), tmp)
                    tmp.replace(RH.RUN / f"chunk_{seed}_at{nstep}.pt")
        assert nstep == RH.CFG["training"]["updates"]
        (RH.D.HERE / f"train_{seed}.json").write_text(json.dumps(dict(
            seed=seed, updates=nstep, exposure=digest.hexdigest(),
            params={n: sum(t.numel() for t in p) for n, p in zip(names, params)}, log=log), allow_nan=False) + "\n")
        torch.save({**{n: net.state_dict() for n, net in zip(names, nets)}, "nstep": nstep}, RH.RUN / f"final{seed}.pt")


if __name__ == "__main__":
    training("--check" in sys.argv)
