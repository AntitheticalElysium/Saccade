"""Can we set a common scale from a little *independent* relative motion?
No supervision at a distance and no subsequent scale corrections.
"""

import json
import sys
import numpy as np
import torch
import grade as G
import data_view as D
import addresses as A
import optics as O
from view_model import noisy_instrument, command_order


def short_sensor():
    return torch.cat(
        [noisy_instrument(G.read(i, "instrument")[:, :65], seed=874 + i) for i in D.SPLIT["dev"]]
    )


def align(v, instrument):
    # Ratio of distance travelled, never absolute coordinates or subsequent positions.
    def length(u):
        return u[:, :65, :2].norm(dim=-1).sum(1)

    return length(instrument) / length(v).clamp(min=1.0e-6)


def review(v, d, u, z):
    # All scores are after the calibration window. Position relative to
    # the camera at step 64 excludes even the score for that short walk.
    a, b = v[:, 65:], u[:, 65:]
    depth, truth = d[:, 65:], z[:, 65:]
    mask = (truth < 25) & (truth > 0.05)
    near = (depth / truth).log().abs() < np.log(1.25)

    def agg(q):
        return G.ci(q.mean(1).numpy()) if q.ndim > 1 else G.ci(q.numpy())

    local = O.integrate(a.double())
    target = O.integrate(b.double())
    return dict(
        range=agg(((near & mask).sum((1, 2)) / mask.sum((1, 2)))),
        step=agg((a[..., :2] - b[..., :2]).norm(dim=-1)),
        final=agg((local[:, -1, :2] - target[:, -1, :2]).norm(dim=-1)),
        whole=agg((local[..., :2] - target[..., :2]).norm(dim=-1)),
    )


@torch.inference_mode()
def main(labels):
    ground, z = A.truth()
    y = short_sensor()
    out = {}
    for name in labels:
        u, d = A.predictions(name)
        alpha = align(u, y)
        check = u.clone()
        check[:, 65:] = 7
        torch.testing.assert_close(align(check, y), alpha)
        common = json.loads((D.HOME / f"dev_{name}.json").read_text())["scale"]
        result = {"global": common, "prefix_scale": G.ci(alpha.numpy())}
        for key, r in [("raw", 1.0), ("monitor", common), ("prefix_motion", alpha[:, None, None])]:
            v = u.clone()
            v[..., :2] *= r
            result[key] = review(v, d * r, ground, z)
        out[name] = result
        print(
            name,
            *[
                (k, *[round(result[k][f][0], 4) for f in ["range", "step", "whole"]])
                for k in ["raw", "monitor", "prefix_motion"]
            ],
            flush=True,
        )
    (D.HOME / "calibration.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda q: q.item()) + "\n"
    )


@torch.inference_mode()
def alternatives(net):
    for i in D.SPLIT["dev"]:
        cmd = command_order(G.read(i, "command")).reshape(-1, 8)
        before = net.prior(cmd).reshape(24, 1000, 3)
        if net.kind == "masked":
            x = G.read(i, "rgb")
            for j in range(len(x)):
                v = x[j].float() / 255.0
                post = net.blind(v[:-1], v[1:])
                masked = net.step(
                    v[:-1], v[1:], cmd[j * 1000 : (j + 1) * 1000], mask=torch.tensor([[0, 1]]).expand(1000, 2)
                )
                torch.testing.assert_close(masked, before[j], rtol=5.0e-5, atol=1.0e-6)
                yield before[j], post
        else:
            for v in before:
                yield v, None


if __name__ == "__main__":
    main(sys.argv[1:])
