"""Only repeat the past-position proposal, with earlier standardization fixed on maps 1-4."""

from pathlib import Path
import sys
import json
import time
import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "20261227_spatial_belief"))
import find as F  # noqa: E402

ROOT = Path.home() / ".cache/saccade_runs/20261227_spatial_belief"


def episode(n):
    return np.load(ROOT / "lives" / f"maze-{n:02d}.npz")


def probe(n, transform):
    data = episode(n)
    g, look = data["geometry"].astype(float), data["look"].astype(float)
    view, xyz, eye = g[:, :12].reshape(-1, 3, 4), g[:, 12:336].reshape(-1, 81, 4), g[:, 336:339]
    true = np.c_[eye[:, :2], np.arctan2(view[:, 2, 1], view[:, 2, 0])]
    mask = xyz[..., 3] < F.FAR
    centre, std = transform if transform else (look.mean((0, 1)), look.std((0, 1)))
    code = (look - centre) / (std + 1.0e-6)
    code /= np.linalg.norm(code, axis=-1, keepdims=True)
    rel = np.concatenate([F.turn(xyz[..., :2] - eye[:, None, :2], -true[:, None, 2]), xyz[..., 2:3]], -1)
    dice = np.random.default_rng([9, n])
    groups = []
    for t in range(300, 1001, 50):
        past = slice(0, t - F.OLD)
        clean = mask[past]
        # Match the draws that the original evaluation spent on the slip controls.
        dice.uniform(0, 2 * np.pi)
        dice.choice([-1, 1])
        dice.permutation(mask[t].sum())
        kept = dice.permutation(clean.sum())[: F.DRAWN]
        dice.permutation(81)
        now = rel[t, mask[t]]
        current = code[t][mask[t]]
        world = (
            now,
            current.astype(np.float32),
            xyz[past][clean][kept, :3].astype(np.float32),
            code[past][clean][kept].astype(np.float32),
        )
        matches = (code[past] * code[t]).sum(-1).mean(1)
        starts = []
        for j in np.argsort(-matches):
            if all(
                np.linalg.norm(true[j, :2] - true[s, :2]) > 2
                or abs((true[j, 2] - true[s, 2] + np.pi) % (2 * np.pi) - np.pi) > 0.8
                for s in starts
            ):
                starts.append(j)
            if len(starts) == 4:
                break
        r = [F.ask(true[j], *world, reach=1.0, weight=F.LOOK) for j in starts]
        pose, _, _ = max(r, key=lambda q: q[1] - q[2])
        best = min(np.linalg.norm(x[:2] - true[t, :2]) for x, _, _ in r)
        groups.append(
            [
                n,
                t,
                np.linalg.norm(pose[:2] - true[t, :2]),
                abs((pose[2] - true[t, 2] + np.pi) % (2 * np.pi) - np.pi),
                best,
            ]
        )
    return np.asarray(groups)


def main():
    old = np.concatenate([np.load(p)["rows"] for p in sorted(ROOT.glob("find-*.npz"))])
    first = old[(old[:, 0] >= 5) & (old[:, 2] == 0) & (old[:, 3] == 99.0)]
    rest = first[np.lexsort((first[:, 1], first[:, 0]))]
    ref = rest[:, [0, 1, 4, 5, 9]]
    rerun = probe(5, None)
    np.testing.assert_allclose(rerun, ref[: len(rerun)], atol=1.0e-6, rtol=0)
    cal = np.concatenate([episode(i)["look"].astype(float) for i in range(1, 5)])
    stats = (cal.mean((0, 1)), cal.std((0, 1)))
    tic = time.monotonic()
    rows = []
    for n in range(5, 25):
        rows.append(probe(n, stats))
        print(n, round(time.monotonic() - tic, 1), flush=True)
    x = np.concatenate(rows)
    np.testing.assert_array_equal(x[:, :2], ref[:, :2])

    def rates(y):
        return np.stack(
            [(y[:, 2] < 0.25) & (y[:, 3] < np.deg2rad(5)), y[:, 2] < 1.0, y[:, 4] < 1.0], -1
        ).astype(float)

    out = {}
    for label, mask in [("all", np.ones(len(x), bool)), ("familiar", rest[:, 6] >= 0.5)]:
        a, b = rates(ref)[mask], rates(x)[mask]
        ids, ix = np.unique(x[mask, 0], return_inverse=True)
        boot = np.random.default_rng(100).integers(0, len(ids), size=(6000, len(ids)))

        def ci(m):
            count = np.bincount(ix)
            sums = np.stack([np.bincount(ix, v) for v in m.T], 1)
            d = sums[boot].sum(1) / count[boot].sum(1)[:, None]
            return np.c_[m.mean(0), np.quantile(d, [0.025, 0.975], axis=0).T]

        out[label] = dict(n=len(a), frozen=ci(b), old=ci(a), change=ci(b - a))
        print(label, len(a), ci(a), ci(b), ci(b - a))
    np.savez_compressed(H / "run/lost.npz", before=ref, after=x)
    (H / "lost.json").write_text(json.dumps(out, default=lambda a: a.tolist(), indent=1) + "\n")


if __name__ == "__main__":
    main()
