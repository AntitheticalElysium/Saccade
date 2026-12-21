"""Independent 7/8 memory encoder. Run only through the last consumed attention residual.
Every frame attends within that frame. No earlier retrieval is an input to this encoder.
"""

from live import *
from copy import copy


def project(m, per, offset, ids):
    den = m.denoiser
    train = torch.is_grad_enabled()
    b, t = per.p.shape[:2]
    parts = list(per.parts())
    noises = []
    for j, world in enumerate(ids):
        st = []
        for g in range(offset // 64, (offset + t + 63) // 64):
            rng = torch.Generator(device=dev).manual_seed(71000 + int(world) * 1000 + g)
            st.append([torch.randn(64, *a.shape[2:], device=dev, generator=rng) for a in parts])
        noises.append([torch.cat(u)[offset % 64 : offset % 64 + t] for u in zip(*st)])
    noisy = [(0.875 * a + 0.125 * torch.stack(n)).flatten(0, 1) for a, n in zip(parts, zip(*noises))]
    fix = per.fix.flatten(0, 1)
    output = []

    class Captured(Exception):
        pass

    # Empty temporal histories need the same-frame mask only. The angle type is still temporal.
    for j in range(0, b * t, 256):
        s = slice(j, j + 256)
        here_fix = fix[s][None]
        n = here_fix.shape[1]
        code = torch.full((1, n), M.shortcut_code(7, 3, 8), device=dev, dtype=torch.long)
        store = []

        def capture(i, y):
            with torch.set_grad_enabled(train):
                value = den.place.value(i // 2, y[:, :, : M.NT].detach(), here_fix)
                store.append(value.view(n, 82, 16)[:, m.visual.slots].half())
            if i == 6:
                raise Captured
            return y

        with torch.no_grad(), T.autocast(dev, m.cfg):
            mem = m.belief.memory(torch.zeros(1, n, 256, device=dev))
            tok, angles = den.embed(tuple(a[s][None] for a in noisy), mem, here_fix)
            angle_t = den.time_angles(torch.zeros((), device=dev), torch.zeros_like(here_fix), here_fix)
            cond = den.cond(code, torch.full_like(code, -1))
            try:
                for i, blk in enumerate(den.blocks):
                    a = angle_t if blk.temporal else angles
                    level = blk
                    if blk.temporal:
                        level = copy(blk)
                        level.temporal = False
                    hook = (lambda z: capture(i, z)) if i % 2 == 0 else None
                    tok = level(tok, (cond, cond), a, None, None, den.phys, place=hook)[0]
            except Captured:
                pass
        assert len(store) == 4
        output.append(torch.stack(store, 2))
    return torch.cat(output).view(b, t, N, 4, 16)


def install():
    import bench

    for module in [bench, sys.modules["__main__"]]:
        if hasattr(module, "observe"):
            module.observe = project


def test():
    start()
    m, _ = load("joint", 4, training=True)
    xs = [lane(28, j, n=512) for j in (0, 8, 16, 23)]
    out = {}
    for t in [64, 128]:
        c, p = panel.data(xs, 32, t)
        ids = [x.g * 24 + x.j for x in xs]
        params = [z for store in m.denoiser.place.stores for z in store.phi_v.parameters()]
        a = J.observe(m, p, 32, ids)
        b = project(m, p, 32, ids)
        loss = torch.randn_like(a)
        g0, g1 = [torch.cat([v.flatten() for v in torch.autograd.grad(y, params, loss)]) for y in (a, b)]
        d = lambda x, y: float((x.float() - y.float()).detach().norm() / x.float().detach().norm())
        out[t] = dict(
            relative=d(a, b),
            per_layer=[d(a[:, :, :, i], b[:, :, :, i]) for i in range(4)],
            gradient=d(g0, g1),
        )
        print(t, out[t])
    from common import save

    save("short_encoder", out)


if __name__ == "__main__":
    test()
