"""Use the previously issued calibration estimate to condition the photometric residual.
The teaching instrument has no absolute locations or ground truth points.
"""

import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
import torch
from cross import J, extra
from expected import S
import scale
import gain

HERE = Path(__file__).parent
OUT = HERE / "run"
FILE = OUT / "link.npz"


@torch.no_grad()
def record():
    assert not FILE.exists()
    training = dict(np.load(scale.TRAIN))
    parameters = json.loads(scale.CAL.read_text())
    a = training["x"].astype(np.float64)
    X = (a - parameters["mean"]) / parameters["std"]
    field = np.exp(np.clip(parameters["line"][0] + X @ np.array(parameters["line"][1:]), -5, 5))
    # A confidence published at the end of each 64-step group.
    weight = np.zeros((96, 16))
    weight[training["indices"], training["start"] // 64 + 1] = field
    weight = np.repeat(weight, 64, axis=1)[:, :1001]
    assert np.all(weight[:, 64:] > 0.0) and not np.any(weight[:, :64])
    files = J.R.D.load_split(J.R.configuration())["train"][1024:1120]
    assert np.array_equal(training["source"], np.array([(f.shard, f.slot) for f in files]))
    rel = np.stack([J.R.D.episode_fields(e)["geometry"][:, -3:].numpy() for e in files])
    measured = scale.disturb(rel, training["amplitude"], 403)
    evidence = []
    for j, e in enumerate(files):
        frames = J.R.D.episode_fields(e)["observations"][..., :3]
        x = torch.cat([scale.local.retina(z) for z in frames.split(256)]).float() / 255.0
        d = torch.cat([gain.model()(p) for p in x.split(192)])
        u = torch.from_numpy(measured[j, 1:])
        score = torch.cat(
            [gain.comparison(x[t : t + 129], d[t : t + 129], u[t : t + 128]) for t in range(0, len(u), 128)]
        )
        evidence.append(score[:, 0].numpy())
        if (j + 1) % 12 == 0:
            print(j + 1, flush=True)
    with FILE.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, x=np.stack(evidence), measured=measured, rel=rel, prior=weight[:, 1:])
    FILE.with_suffix(".partial").replace(FILE)


def learn(data, h):
    u = data["measured"][:, 1:, :2].astype(np.float64)
    observed = data["rel"][:, 1:, :2] - u
    x = gain.rolling(data["x"], h)
    s = data["prior"]
    # Weighted projection of the actual vector error onto the movement.
    vv = (u * u).sum(-1)
    rhs = (observed * u).sum(-1)
    take = np.sum(observed**2)

    def solve(logc):
        q = s / (s + np.exp(logc))
        m = q * q * vv
        a = m.sum()
        b = (m * x).sum()
        d = (m * x * x).sum()
        g = np.array([(q * rhs).sum(), (q * rhs * x).sum()])
        b0 = np.linalg.solve([[a, b], [b, d]], g)
        return (take - g @ b0) / len(vv.ravel()), b0

    best = minimize_scalar(lambda w: solve(w)[0], bounds=(-6, 6), method="bounded")
    assert best.success
    cost, b = solve(best.x)
    return dict(interval=h, intercept=b[0], slope=b[1], prior=np.exp(best.x), loss=cost)


def adjust(s, x, line):
    z = gain.rolling(x, line["interval"])
    return (line["intercept"] + line["slope"] * z) * s / (s + line["prior"])


def run(kind, label, arms, alternate=False):
    f = np.load(OUT / f"gain-{kind}.npz")
    assert np.array_equal(f["index"], J.panel[J.INDEX])
    truth = S.O.integrate(torch.from_numpy(f["u"]).double()).numpy()
    _, ii, mi, t, s, slots, cell = J.eligible()
    seq = np.lexsort((slots, s, ii))
    ix = np.full(len(mi), -1)
    ix[ii[seq]] = seq
    ok = ix >= 0
    m = mi[ok]
    time = t[ok]
    src = s[ix[ok]]
    sample = slots[ix[ok]]
    aim = cell[ok]
    ray = S.O.rays(9, "cpu").flatten(1).T.numpy()[sample] * f["depth"][m, src, sample, None]
    denom = np.bincount(m, minlength=J.N)
    out = {}
    for actual, state in [("measured", "intact"), ("clean", "clean")]:
        r = f[actual].astype(np.float64)
        evidence = f["vision_" + actual][..., 0]
        full = np.load(OUT / (label + "-" + state + ".npz"))
        gpu = full["depth"]
        # Do not silently relax the original cross-device equality test.
        # Grade from the exact camera file and repeat on CPU-generated points.
        sanity = dict(
            identical=np.array_equal(gpu, f["depth"]),
            within_tolerance=np.allclose(f["depth"], gpu, atol=0.002, rtol=0.0002),
            median_relative=float(np.median(abs(f["depth"] / gpu - 1))),
            maximum_relative=float(np.max(abs(f["depth"] / gpu - 1))),
        )
        assert np.array_equal(gpu, np.load(OUT / (label + "-count.npz"))["depth"])
        if not alternate:
            ray = S.O.rays(9, "cpu").flatten(1).T.numpy()[sample] * gpu[m, src, sample, None]
        prior = full["factor"][:, 1:, 0].astype(np.float64)
        prior[:, :63] = 0.0

        def observe(g):
            post, pre = gain.predict(r, g)
            z = post[m, src]
            xyz = np.c_[z[:, :2] + J.drift.turn(ray[:, :2], z[:, 2]), ray[:, 2]]
            hits = J.addresses.project(xyz, pre[m, time], aim)
            return np.bincount(m, hits, minlength=J.N), np.linalg.norm(
                post[:, 200:, :2] - truth[:, 200:, :2], axis=-1
            ).mean(1)

        base, bmean = observe(np.zeros_like(evidence))
        out[state] = {"base": J.ratios(base, denom), "point_comparison": sanity}
        for line in arms:
            response = adjust(prior, evidence, line)
            x, y = observe(response)
            q = out[state][line["interval"]] = dict(
                absolute=J.ratios(x, denom),
                drift=J.ci(y),
                gain=J.ratios(x - base, denom),
                error=J.ci(y - bmean),
            )
            for k, raw in (
                ("constant", adjust((prior > 0) * 0.8432105984942697, evidence, line)),
                ("wrong", adjust(prior, np.roll(evidence, 1, 0), line)),
            ):
                zz, zp = observe(raw)
                q[k] = dict(gain=J.ratios(x - zz, denom), drift=J.ci(y - zp))
            print(kind, actual, line["interval"], np.round(q["gain"], 4), np.round(q["error"], 4))
    return out


def results():
    data = np.load(FILE)
    fits = [learn(data, t) for t in (1, 8, 32, 64)]
    print(fits)
    d = dict(arms=fits, selected=min(fits, key=lambda e: e["loss"])["interval"])
    d["first"] = run("first", "pilotscaled", fits)
    d["first_cpu"] = run("first", "pilotscaled", fits, True)
    with extra():
        d["other_cpu"] = run("other", "pilotcue72", fits, True)
        d["other"] = run("other", "pilotcue72", fits)
    (HERE / "linked_gain.json").write_text(json.dumps(d, indent=1, allow_nan=False, default=float) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "collect":
        record()
    elif sys.argv[1] == "score":
        results()
    else:
        raise ValueError()
