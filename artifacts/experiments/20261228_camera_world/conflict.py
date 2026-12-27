"""The same movement error can have two origins. Use the no-wall forks to diagnose this risk."""

import json
from pathlib import Path
import numpy as np
import judge
from combined import INDEX, panel
from felt import rank
import addresses

HERE = Path(__file__).parent


def main():
    x, y = [np.load(judge.ROOT / f"forecast-{k}.npz")["movement"] for k in ("clean", "intact")]
    ok = (x[:, :, 0] >= 0) & (y[:, :, 0] >= 0)
    a, b = [z[..., ::3].sum(-1) for z in (x, y)]
    with np.load(addresses.panel) as data:
        mm, t, c = [data["move_" + q].astype(int) for q in ("maze", "t", "recorded")]
        mazes = data["mazes"]
        np.testing.assert_array_equal(mazes, panel)
        ix = np.full(len(mazes), -1, dtype=int)
        ix[INDEX] = np.arange(len(INDEX))
        sel = np.arange(len(t))
        q = data["move_motion"][sel, c]
        free = data["move_motion_no_walls"][sel, c]
        delta = np.linalg.norm((q - free)[:, :2], axis=-1)
        speed = np.linalg.norm(free[:, :2], axis=-1)
        tags = data["move_against"].astype(bool)
    r = ix[mm]
    k = t + 1
    valid = (r >= 0) & ok[r, k] & (speed > 0.1)
    u, _ = judge.motions()
    np.testing.assert_allclose(u[r[valid], k[valid]], q[valid], rtol=0, atol=1.0e-4)
    splits = {
        "open": valid & ~tags & (delta < 1.0e-6),
        "first": valid & ~tags & (delta > 0.05),
        "wall": valid & tags & (delta > 0.05),
    }
    stats = {}
    for key, s in splits.items():

        def means(h):
            return [float(x) for x in (np.mean(h), np.median(h), np.quantile(h, 0.9))]

        stats[key] = dict(
            transitions=int(s.sum()),
            walks=len(np.unique(r[s])),
            nll=means(a[r[s], k[s]]),
            impaired=means(b[r[s], k[s]]),
        )
    auc = {}
    for length in (64, 256):

        def blocks(z):
            return np.stack(
                [
                    z[:, i + 1 : i + length][:, (np.arange(i + 1, i + length) % 64) > 0].mean(-1)
                    for i in range(0, z.shape[1] - length, length)
                ],
                axis=-1,
            )

        prev, prev_bad = blocks(a), blocks(b)
        auc[length] = dict(
            blocks=int(prev.size),
            nll_clean=float(prev.mean()),
            nll_bad=float(prev_bad.mean()),
            auc=list(map(float, rank(prev, prev_bad))),
        )
    print(stats)
    print(auc)
    (HERE / "conflict.json").write_text(json.dumps(dict(analysis=stats, past=auc), indent=1) + "\n")


if __name__ == "__main__":
    main()
