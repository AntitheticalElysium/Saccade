"""One body-symmetry assumption, and a noisy turn cue. The human-made comparator
that calls the oracle in physical.py is never imported into the agent."""

from pathlib import Path
import sys, json
from contextlib import nullcontext
from unittest.mock import patch
import torch
import numpy as np
import trial as X
from trial import T, ROOT, LAB, J, cross, one_view
import optics as O


def responses(eps):
    actual = torch.stack([T.SRC(ep)["actions_taken"].long() for ep in eps])
    # This mapping uses the paired commands in collect.py, no observed displacement.
    left_right = torch.tensor([0, 1, 3, 2, 5, 4])
    assert torch.equal(left_right[left_right[actual]], actual)

    def infer(commands):
        return torch.stack([T.policy()(actions=T.vm.command_order(a)) for a in commands])

    side = torch.tensor([1.0, -1.0, -1.0])
    cmd, mirror = infer(actual), infer(left_right[actual])
    folded = (cmd + mirror * side) * 0.5
    reverse = (mirror + cmd * side) * 0.5
    assert torch.equal(reverse, folded * side)

    def fill(x):
        return torch.nn.functional.pad(x, (0, 0, 1, 0)).numpy()

    prior = fill(cmd)
    assert np.array_equal(prior, np.stack([T.measured(e, "command").numpy() for e in eps]))
    return prior, fill(folded)


def with_turn(eps, cmd):
    # Synthetic measurement: a noisy relative angular increment and nothing else.
    true = np.stack([T.SRC(ep)["geometry"][1:, -1].numpy() for ep in eps])
    assert true.shape == (len(eps), 1000)
    gyro = cmd.copy()
    for k, e in enumerate(eps):
        rng = np.random.default_rng([1808, e.shard, e.slot])
        bias = rng.normal() * np.radians(5) / 1000
        sigma = np.radians(5) / np.sqrt(1000)
        gyro[k, 1:, 2] = true[k] + rng.normal(size=1000) * sigma + bias
    assert np.array_equal(gyro[:, :, :2], cmd[:, :, :2])
    return gyro


def before(authority):
    eps = J.episodes(T.R.configuration())
    cmd, reflect = responses(eps)
    return reflect if authority == "reflect" else with_turn(eps, cmd)


def test(group):
    with X.evaluation("command", group == "second", "own") as name:
        src = J.ROOT

        class Alias:
            def __truediv__(self, filename):
                if filename.endswith(".pt"):
                    return src / filename
                assert filename.startswith("command-")
                return LAB / (name + "-" + variant + "-" + filename.split("-", 1)[1])

        with patch.object(J, "ROOT", Alias()):
            for variant in ("reflect", "gyro"):
                u = before(variant)
                with patch.object(J, "motions", lambda: (u, u)):
                    print(name, variant, flush=True)
                    J.run("command", ["count"])
                    with one_view.use():
                        J.run("command", ["intact"])


def check(group, dry):
    with cross.extra() if group == "second" else nullcontext():
        ext = "72" if group == "second" else ""
        name = "command-native" + ext
        _, edge, maze, t, s, c, targets = J.eligible()
        order = np.lexsort((c, s, edge))
        choose = np.full(len(t), -1)
        choose[edge[order]] = order
        good = choose >= 0
        old = s[choose[good]]
        slot = c[choose[good]]
        lane = maze[good]
        gt = J.records()["pose"].numpy()
        real = J.rebase(gt, gt[:, :1])
        delta = J.motions()[0]
        base = LAB / (name + "-count.npz")
        scale = json.loads((ROOT / (name + ".json")).read_text())["conversion"]
        with np.load(base) as a:
            depth = a["depth"]
            rays = O.rays(9, "cpu").flatten(1).T.numpy()[slot] * depth[lane, old, slot, None]
        eps = J.episodes(T.R.configuration())
        cmd, reversed_ = responses(eps)
        estimates = {"original": cmd, "reflect": reversed_, "gyro": with_turn(eps, cmd)}

        def count(x):
            return np.bincount(lane, weights=x, minlength=J.N)

        den = count(np.ones(len(lane)))
        out = {}
        angular = cmd.copy()
        angular[..., 2] = reversed_[..., 2]
        linear = cmd.copy()
        linear[..., :2] = reversed_[..., :2]
        estimates.update(angular=angular, linear=linear)
        pieces = {}
        control = None
        for mode, sensed in estimates.items():
            path = O.integrate(torch.from_numpy(sensed).double()).numpy()
            error = np.linalg.norm(path[:, :, :2] * scale - real[:, :, :2], axis=-1)
            a = path[lane, old]
            xyz = np.c_[a[:, :2] + J.drift.turn(rays[:, :2], a[:, 2]), rays[:, 2]]
            ok = J.addresses.project(xyz, path[lane, t[good]], targets[good])
            if mode == "original":
                control = count(ok)
            angle = np.rad2deg(sensed[:, :, 2].astype(float) - delta[:, :, 2])
            final = angle.sum(1)
            out[mode] = dict(
                bias=float(angle[:, 1:].mean()),
                per_turn=J.ci(np.abs(angle[:, 1:]).mean(1)),
                heading=J.ci(abs(final)),
                wrapped=J.ci(abs(np.remainder(final + 180, 360) - 180)),
                improvement=J.ratios(count(ok) - control, den),
                rms_final=float(np.sqrt(np.mean(final**2))),
                projected=J.ratios(count(ok), den),
                metres=J.ci(error[:, 200:].mean(1)),
            )
            print(
                mode,
                *[round(float(out[mode][k][0]), 5) for k in ("per_turn", "heading", "projected", "metres")],
                round(out[mode]["bias"], 5),
            )
            if dry or mode in ("linear", "angular"):
                continue
            for code in ["count", "intact"]:
                tag = mode + "-" + code
                file = LAB / (name + ("-" if mode == "original" else "-" + mode + "-") + code + ".npz")
                with np.load(file) as a:
                    projection = J.addresses.project(
                        a["sources"][choose[good]], a["prior"][lane, t[good]], targets[good]
                    )
                    drift = np.linalg.norm(a["post"][..., :2] * scale - real[..., :2], axis=2)[:, 200:].mean(
                        1
                    )
                    if code == "count":
                        assert (projection != ok).sum() <= 2
                        assert np.max(abs(a["post"] - path)) < 0.002
                    assert np.array_equal(depth, a["depth"])
                    pieces[tag] = dict(
                        hit=count(projection),
                        place=drift,
                        cell=count(a["weighted"][good]),
                        g1=a["g1"][:, 1:].mean(1),
                    )
                    info = out[mode][code] = dict(
                        hit=J.ratios(pieces[tag]["hit"], den), metres=J.ci(drift), g1=J.ci(pieces[tag]["g1"])
                    )
                    print(tag, round(info["hit"][0], 4), round(info["metres"][0], 3))
        if dry:
            return
        contrast = out["contrast"] = {}
        for mode in ["reflect", "gyro"]:
            for a, b in [
                (mode + "-count", "original-count"),
                (mode + "-intact", mode + "-count"),
                (mode + "-intact", "original-intact"),
            ]:
                x, y = pieces[a], pieces[b]
                contrast[a + " vs " + b] = r = dict(
                    placement=J.ratios(x["hit"] - y["hit"], den),
                    drift=J.ci(x["place"] - y["place"]),
                    g1=np.array(J.bootratio(x["g1"], y["g1"])) - 1,
                    cell=np.array(J.bootratio(x["cell"], y["cell"])) - 1,
                )
                print(a, b, np.round(r["placement"], 4), np.round(r["cell"], 4))
        Path(__file__).with_name("heading" + ext + ".json").write_text(
            json.dumps(out, allow_nan=False, indent=1, default=lambda v: v.tolist()) + "\n"
        )


if __name__ == "__main__":
    role, group = sys.argv[1:]
    assert group in ("first", "second")
    if role == "replay":
        test(group)
    elif role in ("dry", "report"):
        check(group, role == "dry")
    else:
        raise ValueError(role)
