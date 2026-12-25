"""Native AP1. Measure canonical G1 across real contiguous histories, including historical place injection.
Also re-evaluate the same transitions with a reconstruction block before every probe."""

from pilot import RUN, ROOT, torch, T, M, DEV, np, configure, load, initial, SEED, gpu_check
import sys, time


def branch(m, x, mask, schedule="normal", source=None):
    n = len(x["frames"])
    den = m.denoiser
    with T.autocast(DEV, m.cfg):
        ob = m.perception(x["frames"], x["fixation"])
        fix = ob.fix
        active = torch.arange(32, device=DEV)
        patch = (active % 8 >= 2) & (active % 8 <= 5)
        if source is not None:
            ob = ob.replace(
                *(
                    torch.where(patch.view(1, 32, *([1] * (z.ndim - 2))), v.float().clamp(-3, 3).to(z.dtype), z)
                    for z, v in zip(ob.parts(), source)
                )
            )
        ini = initial(m, n)
        early, after = m.record.scan(ob.p, x["first"], ini.record)
        emb = m.belief.percept_embed(ob, after)
        z = m.belief.tokens(emb, x["reward"], x["terminated"], x["action"])
        y, _ = m.belief(z, ini.carry, backend="contiguous")
        prior = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
        mem = m.belief.memory(prior), early

        def prefix(z, v=0):
            return torch.cat([torch.full_like(z[:, :8], v), z], 1)

        valid = prefix(x["valid"])
        ep = prefix(x["episode"])
        pos = prefix(x["position"])
        ff = prefix(fix, 1)
        pl = den.place.run(ini.place, pos, prefix(x["ts"]), ff, ep, valid, 8)
        lev, noise = mask
        tau = [l[0].float() / 8 for l in [lev[0], lev[1], lev[0]]]
        latent = tuple((1 - M._bcast(t, u)) * e + M._bcast(t, u) * u for e, t, u in zip(noise, tau, ob.parts()))
        weight = [0.9 * t + 0.1 for t in tau]
        pl.scale = prefix(weight[0])
        code = tuple(M.shortcut_code(a, b, 8) for a, b in lev)
        orig = den.place.inject

        def changed(i, h, r):
            if schedule == "off":
                r = r.clone()
                r[:, :, 81:90] = 0
            return orig(i, h, r)

        den.place.inject = changed
        try:
            out = den(
                tuple(prefix(z) for z in latent),
                tuple(prefix(z) for z in code),
                prefix(x["prev_action"], -1),
                tuple(prefix(z) for z in mem),
                ff,
                ep,
                valid,
                pl,
                pos=pos,
            )
            yp = tuple(q[:, 8:] for q in out)
        finally:
            del den.place.inject
        err = [
            (v.float() - y.float()).square().flatten(2).mean(2) * w for v, y, w in zip(ob.parts(), yp, weight)
        ]
        allerr = sum(e * w for e, w in zip(err, [1296, 576, 8])) / 1880
        return torch.stack([*err, allerr], -1), yp


def noise(n, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    b = torch.zeros(n, dtype=torch.bool, device=DEV)
    lev = [M.shortcut_levels((n, 32), 8, b, DEV, g) for _ in range(2)]
    jitter = tuple(torch.randn((n, 32, *s), device=DEV, generator=g) for s in [(81, 16), (9, 64), (8,)])
    return lev, jitter


@torch.no_grad()
def run(name, n=8):
    configure()
    m, cfg, ck = load(None if name == "start" else name)
    d = dict(np.load(RUN / "panel.npz"))
    parts = []
    tic = time.monotonic()
    for i in range(0, len(d["ids"]), n):
        if i % 96 == 0:
            gpu_check()
        x = {k: torch.tensor(v[i : i + n, :32], device=DEV) for k, v in d.items() if v.ndim >= 2}
        sched = noise(n, SEED + 2345 + i)
        a, cap = branch(m, x, sched)
        test = noise(n, SEED + 15491 + i)
        b, pc = branch(m, x, test)
        c, _ = branch(m, x, test, source=cap)
        alt = [a, b, c]
        if name == "start":
            dy, yp = branch(m, x, test, "off")
            assert torch.equal(yp[0][:, 0], pc[0][:, 0])
            assert not torch.equal(yp[0][:, 1:], pc[0][:, 1:])
            alt.append(dy)
        parts.append(torch.stack(alt, 1).cpu().numpy())
        if i % 96 == 0:
            print(name, i, round(time.monotonic() - tic, 1))
    a = np.concatenate(parts)
    assert np.isfinite(a).all()
    np.savez_compressed(ROOT / f"native_{name}.npz", loss=a, ids=d["ids"])
    print(name, a[:, :, 8:].mean((0, 2)))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
