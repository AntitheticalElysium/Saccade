"""Test location filtering, smoothing and gradient on multiple actual trajectories and failure cases."""

from pathlib import Path
import sys
import json
import torch
import numpy as np
import walk3

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261228_sensed_place"))
from combined import C, records  # noqa: E402


def relative(a, b):
    d = a.detach().float() - b.detach().float()
    assert torch.isfinite(d).all()
    return [float(d.norm() / b.detach().float().norm().clamp(min=1.0e-9)), float(d.abs().max())]


def run(dev, T, scenario):
    n = 8
    torch.manual_seed(4371)
    toy = C.Where().eval().to(dev)

    def rand(*a):
        return torch.randn(*a, device=dev)

    pose = records()["pose"][2 : n + 2, 122 : 123 + T]
    steps = C.steps(pose).float().to(dev)
    x0 = rand(n, 3) * 0.1
    p0 = torch.diag_embed(torch.tensor([0.03, 0.03, 0.0001], device=dev).repeat(n, 1)).requires_grad_(True)
    # Physical covariance has six degrees of freedom. Test the full symmetric tangent space.
    param = p0
    p0 = (param + param.mT) * 0.5
    at = C.count(x0, steps)[:, 1:] + 0.14 * rand(n, T, 3)
    q = rand(n, T, 3, 3).requires_grad_(True)
    F = q.mT @ q * (10.0 if scenario == "typical" else 150.0 if scenario == "large" else 1.0e-4)
    b = rand(n, T, 3).requires_grad_(True)
    extra = (rand(n, T, 2).square() * 0.00001).requires_grad_(True)
    proof = b, F, at
    slow = toy.follow(x0, p0, steps, proof, extra)
    ref = toy.walked(x0, p0, steps, proof, extra)
    new = walk3.follow(toy, x0, p0, steps, proof, extra)
    none = toy.follow(x0, p0, steps)
    simple = walk3.follow(toy, x0, p0, steps)
    rng = [rand(*k.shape) for k in new]

    def grad(x):
        return torch.autograd.grad(
            sum((k * g).sum() for k, g in zip(x, rng)), (q, b, extra, param, toy.moved), retain_graph=True
        )

    gd = grad(new)
    a, b1 = grad(slow), grad(ref)

    def gaps(a, b):
        return [relative(i, j) for i, j in zip(a, b)]

    # Independent test of settlement on the same filtered inputs, using
    # the original double-precision equations as the reference.
    pred = [v.detach() for v in slow]
    solved = C.carried_back(*pred, steps)
    later = walk3.settle(*pred, steps)
    err = dict(
        mode=scenario,
        steps=T,
        device=dev,
        scan=gaps(new, slow),
        walk=gaps(new, ref),
        dscan=gaps(gd, a),
        dwalk=gaps(gd, b1),
        settle=gaps(later, solved),
        alone=gaps(simple, none),
    )
    if T > 1:
        other = steps.clone()
        other[:, T // 2 :].neg_()
        y = walk3.follow(toy, x0, p0, other, proof, extra)
        err["past"] = max(relative(i[:, : T // 2], j[:, : T // 2])[1] for i, j in zip(y, new))
        err["after"] = relative(y[0][:, T // 2 :], new[0][:, T // 2 :])[1]
        assert err["past"] == 0 and err["after"] > 0
    return err


if __name__ == "__main__":
    dev = "cpu" if len(sys.argv) == 1 else sys.argv[1]
    if dev == "cuda":
        import quiet

        quiet.start()
    reports = {}
    for t in [1, 64, 128]:
        for scenario in ["weak", "typical", "large"]:
            ans = run(dev, t, scenario)
            reports[f"{scenario}-{t}"] = ans
            print(
                t,
                scenario,
                {z: "%.2g" % max(v[0] for v in a) for z, a in ans.items() if isinstance(a, list)},
                flush=True,
            )
    (HERE / ("filter_" + dev + ".json")).write_text(
        json.dumps(reports, indent=1, allow_nan=False, default=lambda q: np.asarray(q).tolist()) + "\n"
    )
