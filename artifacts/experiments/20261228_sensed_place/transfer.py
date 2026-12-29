"""Feed inferred geometry into the new small camera localizer, leaving source and checkpoints alone."""

import math
from pathlib import Path
import time
import sys
import json
import numpy as np
import torch

import data_view as D
import grade as G
import optics as O
from view_model import command_order

SOURCES = D.HOME.parent / "20261228_motion_teaches_sight"
sys.path.insert(0, str(D.HOME.parent / "20261225_grown_together" / "arm/maze"))
CACHE = Path.home() / ".cache/saccade_runs/20261228_motion_teaches_sight"
sys.path[:0] = [str(D.OUT), str(D.HOME.parent / "20261227_spatial_belief")]
import study_math as T  # noqa: E402
import drift  # noqa: E402
import often as often  # noqa: E402

T.ROOT = D.ROOT
T.DEV = "cpu"
dt = torch.float32
# Only identifiers. Recreate the declared order of 20261223_maze_judge/panel.py::join.
# Training imports this geometry, so it must never require or open a DEV judge cache.
panel = np.asarray(sorted(((g, i) for g in D.SPLIT["dev"] for i in range(24)), key=lambda v: (sum(v) % 2, v)))
WHICH = [tuple(map(int, r)) for r in panel[5:25]]


def grab(group, field):
    return (
        torch.stack([group[a][b] for a, b in WHICH])
        if not field
        else torch.stack([group[a][field][b] for a, b in WHICH])
    )


def ingredients(name):
    loaded = torch.load(CACHE / "dev.pt", map_location="cpu", weights_only=True)
    assert loaded["which"][4:] == WHICH
    root = name.split("-")[0]
    label = {"command": "residual", "camera": "video"}.get(root, "noisy") + "_2401_2400"
    pred = {a: dict(np.load(D.OUT / f"pred-{label}-{a}.npz")) for a in sorted(set(a for a, b in WHICH))}
    model = G.fetch(label)
    truth = loaded["pose"][4:]
    if root in ("command", "camera"):
        if root == "command":
            act = grab({a: G.read(a, "command") for a in pred}, None)
            u = model.prior(command_order(act).flatten(0, 1)).view(len(act), 1000, 3)
        else:
            u = torch.from_numpy(np.stack([pred[a]["step"][b, 1:] for a, b in WHICH]))
        factor = json.loads((D.HOME / f"dev_{label}.json").read_text())["scale"]
    else:
        robot = "none" if "clean" in name else "poor"
        if robot == "none":
            u = T.steps(truth).float()
        else:
            # Simulator used only to generate the declared instrument, as in the source.
            u = torch.from_numpy(
                np.stack(
                    [
                        drift.sensed(x.numpy(), drift.ROBOTS[robot], np.random.default_rng([7, i + 5]))
                        for i, x in enumerate(truth)
                    ]
                )
            ).float()
        factor = 1.0
    # Reconstruct the 4th channel independently from RGB on the small model's training scale.
    depth = torch.from_numpy(np.stack([pred[a]["distance"][b] for a, b in WHICH]))
    x = grab({a: G.read(a, "rgb") for a in pred}, None)
    rgb = x.reshape(len(x), 1001, 3, 9, 3, 9, 3).permute(0, 1, 3, 5, 2, 4, 6).reshape(len(x), 1001, 81, 27)
    q = loaded["coarse"][4:]
    assert torch.equal(rgb, q[..., :27])
    rgbd = root in ("oracle", "appearance")
    real = root in ("oracle", "points")
    if rgbd:
        coarse = q
    else:
        grid = torch.cat([model.distance(z.float() / 255) for z in x.flatten(0, 1).split(256)], 0)
        mem = grid.reshape(len(x), 1001, 9, 3, 9, 3).transpose(3, 4).reshape(len(x), 1001, 81, 9)
        torch.testing.assert_close(mem[..., 4], depth, rtol=3.0e-4, atol=0.0005)
        coded = ((mem / 0.1).log() * (255 / math.log(1000))).clamp(0, 255).round().byte()
        coarse = torch.cat([rgb, coded], -1)
    if real:
        rel, solid = loaded["rel"][4:], loaded["solid"][4:]
    else:
        rel, solid = O.rays(9, "cpu").flatten(1).T * depth[..., None], depth < 25
    return u, coarse, loaded["stats"][4:], rel, solid, factor


@torch.inference_mode()
def run(mode, age=1000, rows=1024, cells=12, save=True):
    t0 = time.monotonic()
    dst = D.OUT / f"walk-{mode}-{age}-{rows}-{cells}.npz"
    if dst.exists() and save:
        return
    ck = torch.load(
        D.OUT / ("teacher.pt" if age == 1000 else "full-teacher.pt"), weights_only=False, map_location="cpu"
    )
    m = T.Where().eval()
    m.load_state_dict(ck["nets"][age])
    eye = T.Eye("pilot").eval()
    u, rgb, stats, rel, valid, scale = ingredients(mode)
    code = torch.stack([eye(q, s.float()).half() for q, s in zip(rgb, stats)])
    mean, std = ck["spread"]
    queries = m.code((code - mean.half()) / std.half())
    return walk(m, mode, u, rel, queries, valid, dst, scale, t0, rows, cells, save)


@torch.inference_mode()
def walk(m, mode, u, rel, queries, valid, dst, scale, t0, rows, cells, save=True):
    B, L, N = valid.shape
    x = torch.zeros(B, 3)
    y = torch.diag_embed(torch.tensor([4e-4, 4e-4, 1.0e-5]).expand(B, 3)).clone()
    history = torch.zeros(B, L, 81, 3)
    var = torch.ones(B, L)
    measured = torch.zeros(B, L, 3)
    prior = measured.clone()
    sigma = torch.zeros(B, L, 2)
    trust = torch.zeros(B, L, 2)
    state = None
    arr = torch.arange(B)[:, None]
    rng = torch.Generator().manual_seed(726)
    write = queries
    if "wrong" in mode:
        z = torch.rand(B, L, N, generator=torch.Generator().manual_seed(17))
        write = queries.gather(2, z.argsort(-1)[..., None].expand_as(queries))
    for t in range(L):
        if t:
            lo = max(t - 64, 0) if "recent" in mode else 0
            count = (t - lo) * 81
            sample = torch.randint(count, (rows,), generator=rng) if count > rows else torch.arange(count)
            slot, cell = lo + sample // 81, sample % 81
            q = torch.rand(B, 81, generator=rng)
            ix = (q + valid[:, t].float()).topk(cells, dim=-1).indices

            def here(z):
                return z[arr, t, ix].unsqueeze(1)

            facts = torch.stack([(t - slot).float().log().expand(B, -1), 0.5 * var[:, slot].log()], -1)
            args = (
                history[:, slot, cell],
                write[:, slot, cell],
                facts,
                valid[:, slot, cell],
                torch.full((B,), math.log(max(1.0, count / rows))),
            )
            outs, state = m(x, y, u[:, t - 1 : t], (here(rel), here(queries), here(valid)), args, state)
            x, y, _, _, tr = outs[-1]
            x, y = x[:, 0], y[:, 0]
            trust[:, t] = tr[:, 0]
            prior[:, t] = O.compose(measured[:, t - 1], u[:, t - 1])
        history[:, t] = T.lay(rel[:, t], x)
        var[:, t] = (y[:, 0, 0] + y[:, 1, 1]) * 0.5
        sigma[:, t] = torch.stack([var[:, t], y[:, 2, 2]], -1).sqrt()
        measured[:, t] = x
        if not save and t >= 12:
            break
        if t in (1, 50, 200, 500, 1000):
            print(mode, t, round(time.monotonic() - t0, 2), float(x.norm()), flush=True)
        assert torch.isfinite(x).all() and torch.isfinite(y).all() and (var[:, t] > 0).all()
    if save:
        with dst.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(
                f,
                post=measured.numpy(),
                prior=prior.numpy(),
                sigma=sigma.numpy(),
                dead=T.count(torch.zeros(B, 3), u).numpy(),
                scale=scale,
                trust=trust.numpy(),
            )
        dst.with_suffix(".tmp").replace(dst)
    return time.monotonic() - t0


if __name__ == "__main__":
    if sys.argv[1] == "fixture":
        print("seconds", run(sys.argv[2], save=False))
    else:
        for kind in sys.argv[1:]:
            label, *args = kind.split(":")
            run(label, *map(int, args))
