"""Count actual queried pairs including all previous observations at a matching place."""

from reset import *


def count(pos, life):
    # The learned calibration is translation-equivariant over these ranges. Origin held fixed.
    keys = pos.astype(int)[:, None] + OFF[None]
    x = keys - keys.min((0, 1))
    hist = np.bincount((x[:, :, 0] * (x[:, :, 1].max() + 1) + x[:, :, 1]).ravel())
    score = int((hist * (hist - 1) // 2).sum())
    for gap in range(1, 5):
        u = pos[gap:] - pos[:-gap]
        common = life[gap:] == life[:-gap]
        score -= int(overlap[18 + u[common, 0], 18 + u[common, 1]].sum())
    return [len(pos), score, int(hist.max())]


overlap = np.zeros((37, 37), int)
offsets = OFF[None] - OFF[:, None]
np.add.at(overlap, (18 + offsets[:, :, 0], 18 + offsets[:, :, 1]), 1)


def run():
    stacks = {}
    directory = Path("artifacts/eda/s0")
    with np.load(directory / "s0_train_labels.npz") as f:
        pos = f["s_pos"].astype("i4")
        ns = f["ep_T"] + 1
    assert len(pos) == ns.sum()
    stacks["original"] = np.stack([count(x, np.zeros(len(x))) for x in np.split(pos, ns.cumsum()[:-1])])
    for k in [768, 1250, 2500, 5000]:
        out = []
        for g in range(28, 37):
            with np.load(ph / "run/data" / f"meta{g}.npz") as z:
                for x, l, v, b in zip(z["position"], z["life"], z["valid"], z["first"]):
                    limit = np.flatnonzero(v & ~b)[k - 1] + 1
                    out.append(count(x[:limit], l[:limit]))
        stacks[str(k)] = np.stack(out)
    ids = list(np.random.default_rng(48404).permutation(np.arange(28 * 24, 37 * 24))[:16])
    for g in (64, 256):
        prev = 0
        points = []
        for t in range(g, 2561, g):
            rows = []
            for i in ids:
                with np.load(ph / "run/data" / f"meta{i // 24}.npz") as z:
                    x, l = z["position"][i % 24], z["life"][i % 24]
                rows.append(count(x[:t], l[:t])[1])
            n = sum(rows)
            points.append((n - prev) / (len(ids) * g * len(SLOT)))
            prev = n
        stacks["trace" + str(g)] = np.array(points)
    np.savez_compressed(root / "workload.npz", **stacks)
    summary = {}
    for k, v in stacks.items():
        if v.ndim == 1:
            summary[k] = v.tolist()
            continue
        t, n, _ = v.sum(0)
        summary[k] = dict(
            worlds=len(v),
            frames=int(t),
            pairs=int(n),
            per_site=n / t / len(SLOT),
            max_rows=int(v[:, 2].max()),
        )
    print(summary["original"], summary["2500"])
    (root / "workload.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    run()
