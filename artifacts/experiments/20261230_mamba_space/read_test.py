"""Check the combined derivative against independent tensor operations with attached keys, values and motion."""

from base30 import C, B, D, E, TR, torch, np, save, sha, check, HERE, M, SP, GPU
import spatial29 as R
import read30 as T


def difference(a, b):
    x, y = a.detach().double(), b.detach().double()
    return [float((x - y).abs().max()), float((x - y).norm() / x.norm().clamp_min(1.0e-14))]


def compare():
    assert GPU
    torch.manual_seed(882)
    model, cfg, _ = C.constants(882)
    mem = model.denoiser.place
    b = 2
    d = C.DEV
    pose = torch.cat([D.record(10, j)["position"][:, :45] for j in (2, 4)]).to(d)
    results = []
    for length, new, stop in [(11, 8, 18), (20, 17, 44)]:
        check()
        s = mem.store(b, stop, d)
        slots = len(s.slots)
        seq = torch.arange(stop - length, stop, device=d).repeat(b)
        lane = torch.arange(b, device=d).repeat_interleave(length)
        obs = pose[lane, seq]
        s.point.copy_(SP.point(pose[:, :stop])[:, :, s.slots])
        s.eye.copy_(SP.eye(pose[:, :stop]))
        s.world.fill_(1)
        s.life.fill_(1)
        s.world[0, :6] = -1
        s.quality.normal_(0, 0.025)
        where = torch.ones_like(seq)
        delta = (torch.randn(b * length, stop, 2, device=d) * 0.15).requires_grad_()
        var = (torch.rand(b * length, stop, device=d) * 0.36 + 0.0001).requires_grad_()
        common = T.Dispatch(delta, var)
        index = common.project(s, lane, seq, obs, where, where, stop)
        key, kin, val = [
            0.17 * torch.randn(*shape, device=d)
            for shape in (
                (b, stop, slots, mem.fields.T),
                (b, stop, mem.fields.M),
                (b, stop, slots, mem.c),
            )
        ]
        fresh = tuple(v[:, -new:].clone().requires_grad_() for v in (key, kin, val))
        Q = b * length * slots
        width = model.cfg["denoiser"]["width"]
        raw = mem.ask(torch.randn(Q, width, device=d))
        inquiry = tuple(
            (x.float().detach() + torch.randn_like(x.float()) * 0.02).requires_grad_() for x in raw
        )
        args = (
            *inquiry,
            key.flatten(0, 2),
            kin.flatten(0, 1),
            val.flatten(0, 2),
            *index,
            s.quality.flatten(),
            len(mem.fields.things) * mem.fields.views,
            length,
            *fresh,
        )
        a = R.read(*args)
        z = T.read(*args)
        up = tuple(torch.randn_like(y) for y in z)
        params = (*inquiry, delta, var, *fresh)
        x, y = [torch.autograd.grad(v, params, up, retain_graph=True) for v in (a, z)]
        out = [difference(p, q) for p, q in zip(a, z)]
        err = [difference(p, q) for p, q in zip(x, y)]
        print(length, len(index[0]), out, err, flush=True)
        assert all(float(u.norm()) > 0 for u in x)
        assert all(r < 0.0001 or loss < 2.0e-5 for loss, r in out + err)
        results.append(dict(n=len(index[0]), length=length, forward=out, backward=err))
    save("trainable_read", dict(source=sha(HERE / "read30.py"), test=sha(__file__), results=results))


if __name__ == "__main__":
    compare()
