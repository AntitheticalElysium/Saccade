"""Decompose drift on fixed camera observations. No fitting."""

from pathlib import Path
import json
import sys
from itertools import product, permutations
import numpy as np
from cross import J, extra
import contextlib

HOME = Path(__file__).parent.resolve()


def check(name):
    _, ix, m, t, s, c, k = J.eligible()
    latest = np.full(len(m), -1)
    o = np.lexsort((c, s, ix))
    latest[ix[o]] = o
    view = latest >= 0
    m, t, s, c, k = m[view], t[view], s[latest[view]], c[latest[view]], k[view]
    depth = np.load(J.ROOT / (name + "-count.npz"))["depth"]
    observed = J.S.O.rays(9, "cpu").flatten(1).T.numpy()[c] * depth[m, s, c, None]
    truth = J.records()["pose"].numpy()
    perfect = np.stack([J.drift.maze(i)[1] for i in J.INDEX])[m, s, c]
    wrong = J.drift.ROBOTS["poor"]
    travel = J.rebase(truth, truth[:, :1])
    causes = ["slow_slip", "per_step", "turn"]
    count = np.bincount(m, minlength=J.N)

    def score(a):
        return J.ratios(np.bincount(m, a, minlength=J.N), count)

    records = {}
    hit = {}
    for f in product([0, 1], repeat=3):
        r = tuple(x * z for x, z in zip(wrong, f))
        steps = np.stack(
            [J.drift.sensed(x, r, np.random.default_rng([7, i + 101])) for i, x in enumerate(truth)]
        )
        if sum(f) in (0, 3):
            u = J.motions()[1 if all(f) else 0]
            np.testing.assert_array_equal(u[:, 1:], steps.astype(np.float32))
        import torch

        track = J.S.O.integrate(torch.from_numpy(np.pad(steps, ((0, 0), (1, 0), (0, 0))))).numpy()
        old = track[m, s]
        v = track[m, t]
        title = "+".join(a for a, b in zip(causes, f) if b) or "clean"
        row = records[title] = dict(
            error=J.ci(np.linalg.norm(travel[:, 200:, :2] - track[:, 200:, :2], axis=-1).mean(1))
        )
        for q, h in [("inferred", observed), ("measured", perfect)]:
            point = np.c_[old[:, :2] + J.drift.turn(h[:, :2], old[:, 2]), h[:, 2]]
            valid = J.addresses.project(point, v, k).astype(float)
            row[q] = score(valid)
            hit[f, q] = valid
        print(title, *[round(row[a][0], 5) for a in ["inferred", "measured", "error"]])
    impact = {}
    for key in ("inferred", "measured"):
        last = (1, 1, 1)
        contributions = []
        for a, mechanism in enumerate(causes):
            without = tuple(int(i != a) for i in range(3))
            direct = hit[without, key] - hit[last, key]
            delta = []
            for sequence in permutations(range(3)):
                seen = sequence[: sequence.index(a)]
                before = tuple(int(i in seen) for i in range(3))
                after = tuple(int(i == a or i in seen) for i in range(3))
                delta.append(hit[before, key] - hit[after, key])
            mean = np.mean(delta, 0)
            contributions.append(mean)
            impact.setdefault(mechanism, {})[key] = dict(direct=score(direct), all_orders=score(mean))
        np.testing.assert_allclose(sum(contributions), hit[(0, 0, 0), key] - hit[last, key], atol=2e-14)
    raw = json.loads((HOME / (name + "_addresses.json")).read_text())["all"]
    assert abs(raw["both"][0] - records["slow_slip+per_step+turn"]["inferred"][0]) < 0.0006
    assert abs(raw["depth_only"][0] - records["clean"]["inferred"][0]) < 0.0006
    (HOME / (name + "_drift.json")).write_text(
        json.dumps(dict(count=int(count.sum()), table=records, contribution=impact), indent=1, default=float)
        + "\n"
    )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        with extra() if tag.endswith("72") else contextlib.nullcontext():
            check(tag)
