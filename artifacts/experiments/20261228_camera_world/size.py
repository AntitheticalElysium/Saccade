"""Split the preferred frozen replay descriptively by maze size and interval out of view."""

from pathlib import Path
import json
import numpy as np
from cross import extra, J


def main():
    p = Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz"
    data = np.load(p)
    assert np.array_equal(J.panel, data["mazes"])
    worlds = data["cell_size"][np.unique(data["cell_maze"], return_index=True)[1]]
    sizes = worlds[J.INDEX]
    assert (sizes == 9).sum() == (sizes == 15).sum() == 36
    _, edges, maze, t, s, slot, target = J.eligible()
    select = np.lexsort((slot, s, edges))
    best = np.full(len(maze), -1)
    best[edges[select]] = select
    eligible = best >= 0
    age = t - s[best]
    coords = J.records()["pose"].numpy()
    ref = J.rebase(coords, coords[:, :1])

    def collect(name, mode):
        with np.load(J.ROOT / (name + "-" + mode + ".npz")) as f:
            pre = f["prior"][maze, t]
            old = f["sources"][best]
            metric = np.linalg.norm(ref[..., :2] - f["post"][..., :2], axis=2)
            return J.addresses.project(old, pre, target).astype(float), metric[:, 200:].mean(1), f["weighted"]

    a, u, ae = collect("pilotcue72", "count")
    b, v, be = collect("pilotprotectedslope72", "intact")
    out = {}
    for k, visits, keep in [
        ("small", sizes == 9, eligible),
        ("large", sizes == 15, eligible),
        ("65-128", sizes > 0, eligible & (age <= 128)),
        ("129-256", sizes > 0, eligible & (age >= 129) & (age <= 256)),
        ("257-512", sizes > 0, eligible & (age >= 257) & (age <= 512)),
        ("over512", sizes > 0, eligible & (age > 512)),
    ]:

        def group(values):
            return np.bincount(maze, values * keep, minlength=J.N)[visits]

        def rate(x):
            return J.ratios(group(x), group(eligible))

        n = int(group(eligible).sum())
        item = dict(
            n=n,
            count=rate(a),
            both=rate(b),
            change=rate(b - a),
            cells=np.array(J.bootratio(group(be), group(ae))) - 1,
        )
        if k in ("small", "large"):
            item.update(count_metres=J.ci(u[visits]), both_metres=J.ci(v[visits]))
        out[k] = item
        print(
            k,
            n,
            round(item["count"][0], 4),
            round(item["both"][0], 4),
            np.round(item["change"], 4),
            np.round(item["cells"], 4),
        )
    assert (
        out["small"]["n"] + out["large"]["n"]
        == 7489
        == sum(v["n"] for k, v in out.items() if k not in ("small", "large"))
    )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(out, allow_nan=False, default=lambda v: v.tolist(), indent=1) + "\n"
    )


if __name__ == "__main__":
    with extra():
        main()
