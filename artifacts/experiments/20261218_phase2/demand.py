"""Replay actual TRAIN schedules with labels attached for audit only. No forward pass or fitting here."""

import json
from cohorts import inventory, train_rows, eligible, lane, np, ROOT, RUN


def audit(i):
    b, index = divmod(i, 24)
    z = lane(b, index)
    d, k = inventory(z)
    p = np.load(RUN / f"{b}_p.npy", mmap_mode="r")[index]
    valid = eligible(z, d)
    # Most recent clear state in the complete archive, and evidence of a different answer.
    flat = d["src"]
    addr = d["id"].ravel()[flat]
    key, first, count = np.unique(addr, return_index=True, return_counts=True)
    J = np.arange(len(flat))
    clear = k["clear"].ravel()[flat]
    labels = z["packed"][flat // 81, flat % 81].astype(int)
    last = np.maximum.reduceat(np.where(clear, J, -1), first)
    hi = np.maximum.reduceat(np.where(clear, labels, -1), first)
    lo = np.minimum.reduceat(np.where(clear, labels, 256), first)
    out = []
    for seed in (1812, 1813):
        for ep in range(2):
            rows, order, _ = train_rows(z, d, p, 183650 + i + ep * 2901 + (seed - 1812) * 11335)
            rows = rows[order]
            for role, beg, end in [("normal", 0, 8), ("cold", 8, 12), ("recall", 12, 16)]:
                ts = rows.reshape(6, 16)[:, beg:end].flatten()
                q, c = np.nonzero(valid[ts])
                t = ts[q]
                idx = np.searchsorted(key, d["id"][t, c])
                now = k["clear"][t, c]
                diff = now & (hi[idx] != lo[idx])
                obs = now & (labels[last[idx]] != z["packed"][t, c])
                scores = dict(
                    clear=now,
                    conflict_in_full_store=diff,
                    older_answer_required=obs,
                    current_revision=k["witness"][t, c],
                    cross_life_revision=k["across"][t, c],
                    once=k["once"][t, c],
                    stable=k["stable"][t, c],
                    obstructed=k["occluded"][t, c],
                )
                weight = 1.0 / np.bincount(q)[q]
                out.append(
                    dict(
                        seed=seed,
                        epoch=ep,
                        role=role,
                        world=i,
                        frames=len(ts),
                        sites=len(t),
                        distinct=len(np.unique(ts)),
                        **{a: int(v.sum()) for a, v in scores.items()},
                        exposure={a: float(weight[v].sum()) for a, v in scores.items()},
                    )
                )
    return out


if __name__ == "__main__":
    import concurrent.futures as futures

    with futures.ProcessPoolExecutor(max_workers=3) as pool:
        rows = sum(pool.map(audit, range(96)), [])
    result = {}
    for seed in [1812, 1813]:
        for role in ["normal", "cold", "recall"]:
            rr = [r for r in rows if r["seed"] == seed and r["role"] == role]
            x = {
                k: sum(r[k] for r in rr)
                for k in rr[0]
                if k not in ["seed", "epoch", "role", "world", "exposure"]
            }
            x["exposure"] = {k: sum(r["exposure"][k] for r in rr) / x["frames"] for k in rr[0]["exposure"]}
            x["support_worlds"] = len({r["world"] for r in rr if r["older_answer_required"]})
            print(seed, role, x)
            result[str(seed) + "_" + role] = x
    (ROOT / "demand.json").write_text(json.dumps(result, indent=2) + "\n")
