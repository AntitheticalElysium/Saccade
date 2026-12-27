"""For a returning point, where is the loss and how much is correctable?
Counterfactual measurements below use true geometry for scoring only.
Do not re-feed any of these results into the learner.
"""

from pathlib import Path
import sys
import json
import numpy as np
from cross import extra, J
import contextlib

HERE = Path(__file__).parent


def check(label):
    _, edges, maze, when, old, slot, cell = J.eligible()
    latest = np.full(len(maze), -1, int)
    order = np.lexsort((slot, old, edges))
    latest[edges[order]] = order
    good = latest >= 0
    ids = latest[good]
    lane = maze[good]
    frame = when[good]
    src = old[ids]
    key = slot[ids]
    target = cell[good]
    age = frame - src
    classes = {
        "all": age >= 65,
        "65-128": age <= 128,
        "129-256": (age >= 129) & (age <= 256),
        "257-512": (age >= 257) & (age <= 512),
        "513+": age > 512,
    }
    real = J.records()["pose"].numpy()
    pose = J.rebase(real, real[:, :1])
    rays = np.stack([J.drift.maze(j)[1] for j in J.INDEX])[lane, src, key]
    own = pose[lane, src]
    new = pose[lane, frame]

    def as_point(p, r):
        return np.c_[p[:, :2] + J.drift.turn(r[:, :2], p[:, 2]), r[:, 2]]

    def hit(point, view):
        return J.addresses.project(point, view, target).astype(float)

    def rate(x, m):
        return J.ratios(
            np.bincount(lane, x * m, minlength=J.N), np.bincount(lane, m.astype(float), minlength=J.N)
        )

    def oldpoints(a):
        return a["sources"][ids]

    samples = {
        k: dict(np.load(J.ROOT / (label + "-" + k + ".npz")))
        for k in ("intact", "count", "clean_count", "clean")
    }
    ref = samples["intact"]
    measured = samples["count"]
    depths = ref["depth"][lane, src, key]
    for branch in samples.values():
        assert np.array_equal(branch["depth"], ref["depth"])
    predicted = J.S.O.rays(9, "cpu").flatten(1).T.numpy()[key] * depths[:, None]
    true_hit = hit(as_point(own, rays), new)
    assert true_hit.mean() > 0.995
    u = measured["post"][lane, src]
    v = measured["prior"][lane, frame]
    y = ref["post"][lane, src]
    p = ref["prior"][lane, frame]
    ideal = hit(as_point(own, predicted), new)
    count = hit(oldpoints(measured), v)
    corrected = hit(oldpoints(ref), p)
    assert (
        np.mean(ideal != hit(oldpoints(samples["clean_count"]), samples["clean_count"]["prior"][lane, frame]))
        < 0.001
    )
    assert np.mean(count != hit(as_point(u, predicted), v)) < 0.001
    neither = hit(as_point(u, rays), v)
    future = hit(as_point(y, predicted), p)
    out = {}
    for name, m in classes.items():
        if not m.any():
            continue
        r = out[name] = dict(
            n=int(m.sum()),
            truth=rate(true_hit, m),
            depth_only=rate(ideal, m),
            drift_alone=rate(neither, m),
            both=rate(count, m),
            corrected=rate(corrected, m),
            no_revision_at_output=rate(future, m),
            revision=rate(corrected - future, m),
            benefit=rate(corrected - count, m),
            replace_depth=rate(neither - count, m),
            replace_motion=rate(ideal - count, m),
            wrong_place_only=rate(hit(oldpoints(ref), new), m),
            wrong_camera_only=rate(hit(as_point(own, predicted), p), m),
            correct_camera_and_place=rate(ideal, m),
        )
        print(
            name,
            r["n"],
            {k: round(v[0] * 100, 2) for k, v in r.items() if k not in ("n", "correct_camera_and_place")},
        )
    (HERE / (label + "_addresses.json")).write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    for label in sys.argv[1:]:
        with extra() if label.endswith("72") else contextlib.nullcontext():
            check(label)
