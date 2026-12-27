"""Roll the reliability diagnostics on the sealed stream. Separate learning and scoring."""

import sys
import time
import json
import torch
import numpy as np
import data_view as D
import optics as O
from transfer import T, walk, drift, often, panel
from teach import getrows, measured_range
from grade import ci

IDXS = [*range(5, 25), *range(53, 73)]


def select(q):
    return torch.stack([q[g][s] for g, s in panel[IDXS]])


def evidence(which):
    groups = np.unique(panel[IDXS, 0])
    kind = "residual" if which.startswith("command") else "noisy"
    withsteps = which.startswith("command")
    # No ground-truth pose is needed for a command walk.
    if withsteps:
        steps = select({g: getrows([g], "walkprior") for g in groups})[:, 1:]
        scale = json.loads((D.HOME / "dev_residual_2401_2400.json").read_text())["scale"]
    else:
        # Reproduce the same perturbation per maze as the previous screen.
        # The instrument is the sole use of position data outside grading.
        base = [drift.maze(k)[0] for k in IDXS]
        if "clean" in which:
            steps = torch.from_numpy(np.stack([drift.between(x[:-1], x[1:]) for x in base])).float()
        else:
            steps = torch.from_numpy(
                np.stack(
                    [
                        drift.sensed(x, drift.ROBOTS["poor"], np.random.default_rng([7, k]))
                        for k, x in zip(IDXS, base)
                    ]
                )
            ).float()
        scale = 1.0
    if which.startswith("range"):
        d = select({g: measured_range(g) for g in groups})
    else:
        d = select(
            {g: torch.tensor(np.load(D.OUT / f"pred-{kind}_2401_2400-{g}.npz")["distance"]) for g in groups}
        )
    codes = select({g: getrows([g], "codes") for g in groups})
    return steps, d, O.rays(9, "cpu").flatten(1).T * d[..., None], codes.float(), scale


@torch.inference_mode()
def test(spec):
    which, source, age = spec.split(":")
    dst = D.OUT / f"assay-{which}-{source}-{age}.npz"
    if dst.is_file():
        raise ValueError(f"Already scored {dst.name}")
    cfg = torch.load(D.OUT / f"cue-{which}.pt", weights_only=True, map_location="cpu")
    net = T.Where()
    net.load_state_dict(cfg["nets"][int(age)])
    start = time.monotonic()
    u, d, rel, raw, scale = evidence(source)
    mean, std = cfg["spread"]
    q = net.code(((raw - mean) / std).half())
    return walk(net, source, u, rel, q, d < 25, dst, scale, start, 512, 12)


def cache():
    p = D.OUT / "walkmetric.npz"
    if p.is_file():
        return dict(np.load(p))
    lengths = []
    var = {}
    for j, k in enumerate(IDXS):
        g, rel, cam, valid = drift.maze(k)
        before = often.before(g, rel, valid, 0.25)
        a, c = np.nonzero(
            (before[0] >= 0) & (np.arange(1001)[:, None] >= 200) & (np.arange(1001)[:, None] % 10 == 0)
        )
        delta = g - g[0]
        delta[:, :2] = drift.turn(delta[:, :2], -g[0, 2])
        var[f"g{j}"] = delta
        b, s = before[0, a, c], before[1, a, c]
        var[f"ind{j}"] = np.c_[a, b]
        var[f"pt{j}"] = np.stack([rel[a, c], rel[b, s]], 1)
        lengths.append(len(a))
    var["lengths"] = lengths
    np.savez_compressed(p, **var)
    return var


def numbers(raw, key, z):
    est = raw[key].astype(float)
    est[..., :2] *= float(raw["scale"])
    points = []
    for i, x in enumerate(est):
        g = z[f"g{i}"]
        a = x[z[f"ind{i}"]]
        rel = z[f"pt{i}"]
        match = np.concatenate([a[..., :2] + drift.turn(rel[..., :2], a[..., 2]), rel[..., 2:]], -1)
        d = np.linalg.norm(match[:, 0] - match[:, 1], axis=-1)
        e = np.linalg.norm(g[200:, :2] - x[200:, :2], axis=-1)
        yaw = x[200:, 2] - g[200:, 2]
        sig = raw["sigma"][i, 200:, 0] * float(raw["scale"])
        points.append(
            [
                e.mean(),
                (d < 0.25).mean(),
                (d < 0.5).mean(),
                e[-1],
                np.rad2deg(abs(np.arctan2(np.sin(yaw), np.cos(yaw)))).mean(),
                (e < sig * 2.45).mean(),
                sig.mean(),
                np.quantile(e, 0.95),
            ]
        )
    return np.array(points)


def report():
    z = cache()
    out = {}
    panel = {}
    for fn in sorted(D.OUT.glob("assay-*.npz")):
        raw = dict(np.load(fn))
        code = fn.stem[6:]
        panel[code] = {}
        for key in ("prior", "post", "dead"):
            panel[code][key] = numbers(raw, key, z)
        panel[code]["effect"] = panel[code]["post"] - panel[code]["dead"]
        name = panel[code]
        for what in ["small", "large", "both"]:
            group = {"small": slice(0, 20), "large": slice(20, 40), "both": slice(0, 40)}[what]
            out.setdefault(code, {})[what] = {
                k: {
                    f: ci(vec)
                    for f, vec in zip(
                        ("distance", "align25", "align50", "final", "degrees", "coverage95", "sigma", "q95"),
                        v[group].T,
                    )
                }
                for k, v in name.items()
            }
        s = out[code]["both"]
        print(
            code,
            *[
                round(s[h][k][0], 4)
                for h, k in [
                    ("dead", "distance"),
                    ("post", "distance"),
                    ("dead", "align25"),
                    ("post", "align25"),
                    ("post", "coverage95"),
                ]
            ],
            flush=True,
        )
    if len(panel):
        ref = "inferred-inferred-1600"
        if ref in panel:
            out["vs_inferred"] = {
                name: [ci(x) for x in (q["post"] - panel[ref]["post"]).T] for name, q in panel.items()
            }
        (D.HOME / "own_teacher.json").write_text(
            json.dumps(out, indent=1, allow_nan=False, default=lambda a: a.item()) + "\n"
        )


if __name__ == "__main__":
    for case in sys.argv[1:]:
        if case == "report":
            report()
        else:
            test(case)
