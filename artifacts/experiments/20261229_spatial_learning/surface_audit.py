"""Post-hoc check of what the held-out surface objective actually rewards. No further fitting."""

import json
import numpy as np
from base29 import RUN, HERE, torch, save, sha
import surfaces29 as S
import metric29 as M
import positive29 as A
import belief29 as B
from core29 import section
from unittest.mock import patch


def trace(head, obs):
    h = B.initial(4, "cpu", 0)
    block = []
    for i in range(0, 960, 64):
        data = section(obs, i, i + 64)
        y = head.predict(h, data, head.encode(data, i), torch.zeros((4, 64, 256)))
        block.append(S.earlier(data, y))
        h = y.after()
    return tuple(torch.cat(vals, 1) for vals in zip(*block))


def direction(v):
    return v.norm(dim=-1)


@torch.no_grad()
def audit():
    seed = 1381
    paths = {k: RUN / f"{k}_{seed}.pt" for k in ("phase_period", "surfaces")}
    output = dict(seed=seed, parameters={k: sha(v) for k, v in paths.items()}, code=sha(__file__))
    assert json.loads((HERE / f"surfaces_{seed}.json").read_text())["code"]["surfaces29.py"] == sha(
        S.__file__
    )
    with patch.object(B, "clock", M.ORG):
        nets = []
        for file in paths.values():
            h = M.build("period")("local")
            h.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
            nets.append(h)
        for mode in ("clean", "good", "poor"):
            wide = {}
            for j in range(0, 24, 4):
                obs, truth = A.data([(20, k, mode, 28439) for k in range(j, j + 4)], "all")
                days = obs["selected"].long()
                age = torch.arange(960)[None, :, None] - days
                now = torch.arange(4)[:, None, None]

                def xy(p):
                    return B.rot(p[now, days, :2] - p[:, :, None, :2], -p[..., 2:3])

                reported = xy(obs["pose"])
                goal = xy(truth) - reported
                x, px = trace(nets[0], obs)
                y, py = trace(nets[1], obs)
                zero = torch.zeros_like(x)
                sigma = torch.full_like(px, 0.01)
                pre = S.sensor(obs["pairs"])
                a, q, r = pre
                # The largest component of the normal tensor is the best supported direction.
                zz = (q.mT @ goal[..., None, :, None]).squeeze(-1)
                available = a[..., 1]
                mistake = (r[..., 1] - zz[..., 1]).abs()

                def observed(y):
                    return (y * available).sum(-1) / available.sum(-1).clamp_min(1.0e-10)

                def discrepancy(d, var):
                    return S.direction_score(d, var, pre)

                slope = (y * reported).sum(-1) / direction(reported).square().clamp_min(0.01)
                values = dict(
                    knownnorm=direction(goal),
                    phys_measure=direction(x - goal),
                    phys_surfaces=direction(y - goal),
                    forecast_measure=px.sqrt(),
                    forecast_surfaces=py.sqrt(),
                    physical_comparison_mean=observed(mistake),
                    over_10cm=observed((mistake > 0.1).float()),
                    over_25cm=observed((mistake > 0.25).float()),
                    align_fixed=discrepancy(y, sigma),
                    no_change_fixed=discrepancy(zero, sigma),
                    actual_fixed=discrepancy(goal, sigma),
                    measure_fixed=discrepancy(x, sigma),
                    training_loss=discrepancy(y, py),
                    actual_same_sigma=discrepancy(goal, py),
                    untouched_same_sigma=discrepancy(zero, py),
                    measure_same_sigma=discrepancy(x, py),
                    measured_both=discrepancy(x, px),
                    slope=slope,
                    visible_mass=available.mean(-1),
                )
                visible = available.sum(-1) > 0
                for key, ok in (("short", age <= 64), ("long", age > 64), ("all", age >= 5)):
                    include = visible & (age >= 5) & ok
                    table = wide.setdefault(key, {})
                    for col, what in values.items():
                        table.setdefault(col, []).append(
                            torch.stack([include.sum((1, 2)), (what * include).sum((1, 2))], 1).numpy()
                        )
            out = output[mode] = {}
            for key, table in wide.items():
                q = out[key] = {}
                for tag, batches in table.items():
                    n, v = np.concatenate(batches).astype(float).T
                    q[tag] = float(v.sum() / n.sum())
                q["observations"] = int(n.sum())
                print(
                    mode,
                    key,
                    {
                        k: round(v, 4)
                        for k, v in q.items()
                        if k
                        in (
                            "knownnorm",
                            "phys_surfaces",
                            "over_10cm",
                            "align_fixed",
                            "actual_fixed",
                            "training_loss",
                            "actual_same_sigma",
                            "measured_both",
                        )
                    },
                    flush=True,
                )
    save("surface_audit", output)


if __name__ == "__main__":
    audit()
