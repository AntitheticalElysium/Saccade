"""Repeat the original no-default quartet analysis on later saved learners.
Keep both donor schedules and every score definition as previously recorded.
"""

import ast, sys, gc
import numpy as np
from forecast import setup, REVIEW, R


def load_plans():
    sys.path.insert(0, str(REVIEW))
    from design import meta

    src = REVIEW / "nonstandard.py"
    tree = ast.parse(src.read_text())
    tree.body = [v for v in tree.body if isinstance(v, ast.FunctionDef) and v.name == "choose"]
    ns = {"np": np}
    exec(compile(tree, str(src), "exec"), ns)
    m = meta()
    orders = {
        k: ns["choose"](m, k, n, seed) for k, n, seed in [("zombie_damage", 2, 484), ("fatigue_period", 30, 485)]
    }
    with np.load(REVIEW / "rare_settings.npz") as expected:
        for name, ids in orders.items():
            np.testing.assert_array_equal(ids, expected[name])
    return m, orders


def run(role, age):
    p, x = setup(role, age)
    from amount import forecast

    m, orders = load_plans()
    w, cfg = p.load()
    torch = p.torch
    meta = dict(np.load(REVIEW / "craftax_metadata.npz"))
    bins = w.outcome.bin_of(-0.1 * torch.arange(6))
    assert len(bins.unique()) == 6
    dest = R / f"law_{role}_{age}"
    dest.mkdir(exist_ok=True)
    with torch.no_grad():
        for name, group in orders.items():
            for j, ids in enumerate(group):
                fn = dest / f"{name}_{j:02d}.npz"
                if fn.exists():
                    continue
                states = [x.prep(w, cfg, int(t)) for t in ids]
                rows = []
                for i, ev in enumerate(states):
                    arms = []
                    np.testing.assert_allclose(ev["c"]["reward"][~ev["c"]["first"]].numpy(), meta["reward"][ids[i]])
                    for swap in (1, 2):
                        assert (m[name][ids[i]] == m[name][ids[i ^ swap]]) == (swap == 1)
                        pred, observed = forecast(w, ev, states[i ^ swap], bins)
                        arms.append(np.column_stack([pred, observed]))
                    data = np.stack(arms)
                    # AP1.5 exposes a settled transition after its temporal
                    # lag. Its frame zero has no preceding reward row. The
                    # new parent exposes its first block at frame 64.
                    horizon = 64 if p.NEW else 1 + w.belief.association.lag
                    early = meta["clock"][ids[i]] < horizon
                    np.testing.assert_array_equal(data[0, early], data[1, early])
                    rows.append(data)
                result = np.stack(rows)
                assert result.shape == (4, 2, 2520, 7) and np.isfinite(result).all()
                with fn.with_suffix(".temp").open("wb") as f:
                    np.savez_compressed(f, ids=ids, result=result)
                fn.with_suffix(".temp").replace(fn)
                del states, rows, ev
                gc.collect()
                p.note(role, age, name, j + 1, len(group))
    assert not torch.cuda.is_initialized()
    report(role, age)


def report(role, age):
    m, orders = load_plans()
    from outcomes import save
    from forecast_metrics import c, late, tired, wake, target, signed

    src = REVIEW / "nonstandard.py"
    tree = ast.parse(src.read_text())
    tree.body = [v for v in tree.body if isinstance(v, ast.FunctionDef) and v.name in ("report", "assess")]
    table = {}
    root = R / f"law_{role}_{age}"
    for name, order in orders.items():
        all_ = []
        for j, ids in enumerate(order):
            with np.load(root / f"{name}_{j:02d}.npz") as w:
                np.testing.assert_array_equal(w["ids"], ids)
                all_.append(w["result"])
        table[name] = (order, np.stack(all_))
    ns = dict(
        np=np,
        D=REVIEW,
        c=c,
        late=late,
        tired=tired,
        wake=wake,
        target=target,
        signed=signed,
        dump=lambda name, d: save(f"specific_{role}_{age}", d),
    )
    exec(compile(tree, str(src), "exec"), ns)
    ns["report"](table, m)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
