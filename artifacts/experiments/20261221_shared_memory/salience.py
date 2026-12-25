"""A read-only transfer diagnostic. Apply strength learned by Mamba to real spatial histories, matching content logits."""

from chronology import np, json, layout, R
from pathlib import Path

layout.RUN = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"


def run(A=None, tags=("uniform", "learned", "short"), prefix="salience"):
    if A is None:
        A = [np.load(R / "run" / f"{name}_terms.npz")["gate"] for name in ("gated", "gated+short")]
    assert len(A) + 1 == len(tags) and tags[0] == "uniform"
    case = {}
    arrays = {}
    for i in range(96):
        g, j = divmod(888 + i, 24)
        z = layout.lane(g, j)
        idx, truth = layout.inventory(z)
        t, k = divmod(idx["src"], 81)
        old = np.arange(len(t))
        a = idx["a"][t, k]
        assert np.array_equal(idx["before"][t, k], old - a)
        n = idx["amount"][t, k]
        # The write strength is computed after the consequence. Associate it with the observation just received.
        ok = z["valid"] & ~z["first"]
        assert ok.sum() == 5000
        weight = np.zeros((len(tags), z["n"]))
        weight[0, ok] = 1.0
        for h, v in enumerate(A):
            weight[h + 1, ok] = np.exp(v[i, :, 0].astype(float))
        for label, mask in [
            ("nonterminal_negative", ok & (z["reward"] < 0) & ~z["done"]),
            ("positive", ok & (z["reward"] > 0)),
            ("quiet", ok & (z["reward"] == 0) & ~z["done"]),
            ("terminal", ok & z["done"]),
        ]:
            case.setdefault("weight_" + label, []).append(np.r_[weight[:, mask].sum(1), mask.sum()])
        # Compute prefix mass on each true cell type, restricted to previous legal sightings.
        values = z["packed"][t, k]

        def window(q):
            cs = np.c_[np.zeros(len(tags)), q.cumsum(1)]
            return cs[:, a + n] - cs[:, a]

        w = weight[:, t]
        total = window(w)
        current = np.zeros_like(total)
        codes = values[values < 32]
        for kind in np.unique(codes):
            good = values == kind
            current[:, good] = window(w * good)[:, good]
        eligible = total[0] > 0
        for label, flag in [("revision", "witness"), ("obstruction", "occluded"), ("unchanged", "stable")]:
            sel = truth[flag][t, k] & eligible
            test = current[:, sel] / total[:, sel].clip(1e-16)
            case.setdefault(label, []).append(np.r_[test.sum(1), sel.sum()])
    rg = np.random.default_rng(1885)
    boot = rg.multinomial(96, np.ones(96) / 96, 10000)
    for label, vals in case.items():
        e = np.stack(vals)
        n = e[:, -1]
        w = boot @ n
        row = {"n": int(n.sum())}
        for k, tag in enumerate(tags):
            y = e[:, k]
            delta = (boot @ (y - e[:, 0])) / w.clip(1)
            row[tag] = dict(
                mean=float(y.sum() / n.sum()),
                delta=float((y - e[:, 0]).sum() / n.sum()),
                ci=np.quantile(delta, [0.0125, 0.9875]).tolist(),
            )
        arrays[label] = e
        case[label] = row
        print(label, row["n"], *[round(row[q]["mean"], 5) for q in tags], flush=True)
    np.savez_compressed(R / f"{prefix}.npz", **arrays)
    (R / f"{prefix}.json").write_text(json.dumps(case, indent=1) + "\n")


if __name__ == "__main__":
    run()
