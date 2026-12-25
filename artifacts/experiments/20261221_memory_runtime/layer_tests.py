"""Layer and gradient comparisons on trained tensors."""

from optimize import *
import layers


def pair(x, y):
    a = x.float().detach()
    b = y.float().detach()
    return [float((a - b).abs().max()), float((a - b).norm() / b.norm().clamp_min(1.0e-10))]


def report():
    start()
    m = panel.getarm("joint")
    torch.manual_seed(167)
    r = {}
    first = torch.zeros((4, 128), device=dev, dtype=torch.bool)
    first[1, 4] = True
    first[2, [31, 111]] = True
    first[3, 99] = True
    x = torch.randn(4, 128, 81, 16, device=dev)
    init = torch.randn_like(m.record.zero(4, dev))
    ref = m.record.scan(x, first, init)
    r["scan"] = [pair(a, b) for a, b in zip(scan(m.record, x, first, init), ref)]
    del ref
    aa, bb = 4, 8
    x = torch.randn(aa, bb, 95, 256, device=dev, requires_grad=True)
    a, b = [
        torch.randn(aa, bb, 1536, device=dev, dtype=torch.bfloat16)[:, :, :512].detach().requires_grad_()
        for _ in range(2)
    ]

    def records(key, y, z, params):
        v = torch.randn_like(y)
        t = torch.autograd.grad(y, params, v, retain_graph=True)
        u = torch.autograd.grad(z, params, v)
        r[key] = [pair(y, z), *[pair(j, k) for j, k in zip(t, u)]]
        print(key, r[key], flush=True)

    rms0 = nn.RMSNorm(256, elementwise_affine=False)
    records("norm", layers.NormMix.apply(x, a, b), FU.Modulate.apply(rms0(x), a, b, None, 81, 9), [x, a, b])
    z = torch.zeros(aa, bb, 91, 16, device=dev)
    z[:, :, m.visual.slots] = torch.randn(aa, bb, N, 16, device=dev)
    z.requires_grad_(True)
    mem = m.denoiser.place
    mem.gate[0].requires_grad_(True)
    with T.autocast(dev, m.cfg):
        original = mem.inject(0, x, z)
        new = layers.inject(mem, 0, x, z)
    zgrad = torch.randn_like(original)

    def grad(y):
        dx, dg, dz = torch.autograd.grad(y, (x, mem.gate[0], z), zgrad)
        return dx, dg, dz[:, :, m.visual.slots]

    r["inject"] = [pair(new, original), *[pair(a, b) for a, b in zip(grad(new), grad(original))]]
    print("inject", r["inject"])
    with torch.no_grad(), T.autocast(dev, m.cfg):
        x = panel.lane(28, 5)
        d, per = panel.data([x], 10, 16)
        p, v = per.p.transpose(0, 1), per.v.transpose(0, 1)
        c = d["prev_action"].transpose(0, 1)
        h0 = torch.randn(16, 1, 256, device=dev)
        ctx = m.belief.memory(h0)
        pos = d["position"].transpose(0, 1)
        den = m.denoiser
        rec = m.record.zero(16, dev)[:, None]
        inp = GR.physical_base(den, p, v, rec, torch.full_like(c, 34), c)
        i = torch.arange(81, device=dev)
        angles = torch.cat(((i % 9)[:, None] * den.f_space, (i // 9)[:, None] * den.f_space), -1)
        angles = torch.cat((angles, angles.new_zeros((1 + den.K, angles.shape[-1]))), 0)[None, None, None]
        rot = angles.cos(), angles.sin()
        theta = den.time_angles(torch.zeros((), device=dev), pos).unsqueeze(-3)
        sp = theta.cos(), theta.sin()
        s = GR.current_tokens(den, inp, ctx, rot, sp)
        o = current_tokens(den, inp, ctx, rot, sp)
        r["look"] = pair(o, s)
        print("look", r["look"])
    save("layer_check", r)


if __name__ == "__main__":
    report()
