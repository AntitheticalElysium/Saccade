from access import Agent, Bank, S, L, SEED, DEV, torch, np, T, M, F, RUN, ROOT, gpu_check
from live import acquire, branch, teach
import sys, time, json


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def prepare():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.72)
    torch.backends.cuda.matmul.allow_tf32 = False


def norm(module):
    x = [v.grad.detach().float().square().sum() for v in module.parameters() if v.grad is not None]
    return float(torch.stack(x).sum().sqrt()) if x else 0.0


def eye_fit(a, b, l, j, seed, n=4, steps=2):
    win, y = teach(b, l, j, seed, n)
    assert torch.isfinite(y).all()
    if a.check:
        w0, y0 = teach(b, l, j, seed, n, True)
        assert torch.equal(win, w0.flip(1))
        print("label parity", float((y - y0.flip(1)).abs().max()), flush=True)
        torch.testing.assert_close(y, y0.flip(1), rtol=0.01, atol=0.01)
    target = (y - y.mean(1, keepdim=True)) / a.eye.scale
    for it in range(steps):
        a.eopt.zero_grad(set_to_none=True)
        s = torch.full((len(j), 1), l.start + l.n - 2, dtype=torch.long, device=DEV)
        with T.autocast(DEV, a.cfg):
            ctx = b.context(a.eye.read, j, s)
            logits = a.eye(l.shot.feat[j], ctx)
            z = logits.gather(1, win[..., None].expand(-1, -1, 2))
            loss = (z - z.mean(1, keepdim=True) - target).square().mean()
        loss.backward()
        gn = norm(a.family.ask.eye)
        torch.nn.utils.clip_grad_norm_(
            [*a.eye.parameters(), *a.family.ask.eye.parameters()], 1.0, error_if_nonfinite=True
        )
        a.eopt.step()
    return dict(eye_loss=float(loss.detach()), grad_eye=gn, credit=float(target.abs().mean()), sites=len(j))


def update(b, start, k, seed, micro=2):
    a = b.agent
    m = a.m
    t0 = clock()
    if start == 0:
        b.rtrain = m.record.zero(b.b, DEV)
    l = acquire(b, start, seed)
    t1 = clock()
    a.opt.zero_grad(set_to_none=True)
    rec = []
    split = b.rows.split(micro)
    for r in split:
        terms, snap, state = branch(b, l, r, b.rtrain[r], seed + 100 + int(r[0]), True)
        b.rtrain[r] = state.detach()
        loss = (m.harmoniser(T.groups(terms)) + terms["noise"]) / len(split)
        loss.backward()
        rec.append(
            [
                float(terms["g1"].detach()),
                float(snap.rms),
                float(snap.older.mean()),
                float(snap.mass.mean()),
                float(snap.joint.mean()),
            ]
        )
        del terms, snap, loss, state
    t2 = clock()
    stats = dict(
        g1=float(np.mean(rec, 0)[0]),
        replay_max=float(np.max(rec, 0)[1]),
        older=float(np.mean(rec, 0)[2]),
        mass=float(np.mean(rec, 0)[3]),
        joint=float(np.mean(rec, 0)[4]),
    )
    for n, x in [
        ("place", a.h),
        ("den", m.denoiser),
        ("body", m.belief),
        ("belief", a.family.ask.belief),
        ("write", a.family.write),
        ("physical", a.family.ask.physical),
    ]:
        stats["grad_" + n] = norm(x)
    valid = b.life[:, start + S - 10] == b.life[:, start + S - 1]
    eligible = b.rows[valid]
    if len(eligible):
        stats.update(eye_fit(a, b, l, eligible, seed + 500))
    nn_params = [v for g in a.opt.param_groups for v in g["params"]]
    norm0 = torch.nn.utils.clip_grad_norm_(nn_params, 1.0, error_if_nonfinite=True)
    a.opt.step()
    t3 = clock()
    return dict(
        step=k,
        seconds=t3 - t0,
        acquire=t1 - t0,
        world=t2 - t1,
        eye=t3 - t2,
        norm=float(norm0),
        peak=torch.cuda.max_memory_allocated() / 2**30,
        **stats,
    )


def smoke():
    prepare()
    a = Agent("copy")
    a.check = True
    print("loaded", a.eye.scale, flush=True)
    b = Bank(a, list(range(504, 508)))
    for i in range(3):
        print(update(b, S * i, i, SEED + 2000 * i, 4), flush=True)


if __name__ == "__main__":
    smoke()
