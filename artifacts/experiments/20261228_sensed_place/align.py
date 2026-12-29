"""One small optical update, evaluated only after seeing the camera. No position labels."""

import json
import sys
import torch
import numpy as np
import torch.nn.functional as F

import optics as O
import data_view as D
import addresses as A
import controls
import grade as G
from view_model import command_order


def intensity(prev, depth, step):
    grid, z = O.grid(depth, step)
    ok = (z > 0.01) & (grid.abs() <= 1).all(-1)
    return F.grid_sample(prev, grid, padding_mode="border", align_corners=True)[:, 0], ok


def gradient(prev, d, u):
    a, b, t = u.reshape(-1, 3, 1, 1).unbind(1)
    xf, xl, xu = O.rays(d.shape[-1], d.device).unbind(0)
    forward = (t.cos() * xf - t.sin() * xl) * d
    left = (t.sin() * xf + t.cos() * xl) * d
    up = xu * d
    z = O.C * (forward + a) - O.S * up
    factor = O.FOCAL / z.clamp(min=0.01)
    x0 = -factor * (left + b)
    y0 = -factor * (O.S * (forward + a) + O.C * up)
    x = O.pixel_location(O.CENTER + x0, 27)
    y = O.pixel_location(O.CENTER + y0, 27)
    grid = torch.stack([x, y], -1) / 13.0 - 1.0
    good = (z > 0.01) & (grid.abs() <= 1.0).all(-1)
    with torch.enable_grad():
        q = grid.detach().requires_grad_(True)
        pred = F.grid_sample(prev, q, padding_mode="border", align_corners=True)[:, 0]
        gx, gy = torch.autograd.grad(pred.sum(), q)[0].unbind(-1)
    # The inverse adaptive sampling grid has two bins with width 2 and one with width 3.
    sx, sy = [torch.where((k + O.CENTER - 1.5).remainder(7.0) > 4, 1.0 / 3, 0.5) / 13.0 for k in (x0, y0)]
    fwd = -(O.C * (x0 * gx * sx + y0 * gy * sy) + O.S * O.FOCAL * gy * sy) / z.clamp(min=0.01)
    side = -gx * sx * factor
    jac = torch.stack([fwd, side, side * forward - fwd * left], -1)
    return pred.detach(), good, jac


def test():
    gen = torch.Generator().manual_seed(7787)
    x = torch.rand(7, 1, 27, 27, generator=gen)
    d = torch.rand(7, 27, 27, generator=gen) * 10 + 0.6
    u = torch.randn(7, 3, generator=gen) * 0.125
    y, ok, jac = gradient(x, d, u)
    v = u.clone().requires_grad_()
    ref, mask = intensity(x, d, v)
    assert (ok == mask).all()
    assert ((y - ref).abs() * mask).max() < 1e-4
    weight = torch.randn(y.shape, generator=gen) * ok
    truth = torch.autograd.grad((ref * weight).sum(), v)[0]
    real = (weight[..., None] * jac).sum((1, 2))
    err = (real - truth).norm() / truth.norm()
    assert err < 0.0002, err
    return float(err)


def refine(left, right, depth, start, return_all=False):
    x = left.mean(1, keepdim=True)
    target = right.mean(1)
    states = [start]
    u = start
    for _ in range(3):
        pred, ok, j = gradient(x, depth, u)
        delta = target - pred
        # Robust log absolute residual. Omitted pixels contribute zero information.
        w = ok.float() / ((0.025 + delta.abs()) * torch.sqrt(delta.square() + 0.005**2))
        y = delta.flatten(1)
        j = j.flatten(1, 2)
        jt = (w.flatten(1)[..., None] * j).mT
        h = jt @ j
        b = jt @ y[..., None]
        damping = (
            0.1 * torch.diag_embed(h.diagonal(dim1=-1, dim2=-2)) + torch.eye(3, device=h.device)[None] * 1e-3
        )
        step = torch.linalg.solve(h + damping, b).squeeze(-1)
        u = u + step
        states.append(u)
    return torch.stack(states, 1) if return_all else u


def run(source, stress):
    err = test()
    assert source in ("video", "residual", "noisy")
    name = source + "_2401_2400"
    net = G.fetch(name)
    factor = json.loads((D.HOME / f"dev_{name}.json").read_text())["scale"]
    label = "align_" + source + ("_wrong" if stress else "")
    dst = D.OUT / f"{label}.npz"
    if not dst.exists():
        moves, dist = A.predictions(name)
        depth = []
        states = []
        loss = []
        for g in D.SPLIT["dev"]:
            x = G.read(g, "rgb")
            cmds = G.read(g, "command") if source == "residual" else None
            with torch.no_grad():
                for j, imgs in enumerate(x):
                    y = imgs.float() / 255.0
                    r = (g - 2) * 24 + j
                    u = moves[r, 1:] if cmds is None else net.prior(command_order(cmds[j]))
                    d = torch.cat([net.distance(z) for z in y.split(256)])
                    torch.testing.assert_close(d[:, 1::3, 1::3].flatten(1), dist[r], rtol=2e-4, atol=1e-4)
                    hist = x[(j + 2) % 24, :-1].float() / 255.0 if stress else y[:-1]
                    found = []
                    for sl in range(0, 1000, 100):
                        k = slice(sl, sl + 100)
                        found.append(refine(hist[k], y[1:][k], d[1:][k], u[k], True))
                    total = torch.cat(found)
                    for t in (0, 3):
                        v, inside = intensity(y[:-1].mean(1, keepdim=True), d[1:], total[:, t])
                        residual = torch.where(inside, v, y[:-1].mean(1))
                        loss.append(float((y[1:].mean(1) - residual).abs().mean()))
                    states.append(F.pad(total, (0, 0, 0, 0, 1, 0)))
                    depth.append(dist[r])
            print(source, g, "ok", flush=True)
        steps = torch.stack(states).numpy()
        assert np.isfinite(steps).all()
        np.savez_compressed(dst, u=steps, d=torch.stack(depth).numpy(), photo=np.reshape(loss, (-1, 2)))
    raw = np.load(dst)
    u, z = torch.from_numpy(raw["u"]), torch.from_numpy(raw["d"])
    truth, d = A.truth()
    u[..., :2] *= factor
    z *= factor
    out = dict(derivative_check=err, scale_for_scoring=factor, photo=list(raw["photo"].mean(0)), stage=[])
    for i in range(4):
        pred = u[:, :, i]
        e = (pred[..., :2] - truth[..., :2]).norm(dim=-1)
        at = (O.integrate(pred.double()) - O.integrate(truth.double()))[..., :2].norm(dim=-1)
        delta = (pred[..., 2] - truth[..., 2]).abs().rad2deg()
        s = dict(
            step=G.ci(e[:, 1:].mean(1).numpy()),
            yaw=G.ci(delta[:, 1:].mean(1).numpy()),
            distance=G.ci(at[:, 1:].mean(1).numpy()),
            bad=G.ci((e[:, 1:] > 0.20).float().mean(1).numpy()),
        )
        if i in (0, 3):
            s["physical"] = controls.assess(pred, z, truth, d)
            s["before"] = A.use(label + str(i), pred, z, u[:, :, 0])
        print(i, *(f"{k}={s[k][0]:.4f}" for k in ("step", "yaw", "distance", "bad")), flush=True)
        out["stage"].append(s)
    (D.HOME / (label + ".json")).write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda x: x.item()) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1], "wrong" in sys.argv)
