"""Re-run the 26 December availability test on a learner that trained across 256 steps.
Use the actual archived intervention, including its subsequent evolving writes.
"""

from unittest.mock import patch
from dataclasses import replace
import ast, sys, gc
import numpy as np
from forecast import setup, D, REVIEW, R
from outcomes import gather, save
from paired import estimate

FILE = D.parent / "20261226_query_speed" / "blocks.py"


def procedure(age):
    # The old entry point pins the one-fifth prototype, so reuse only its
    # two actual test functions and arm list with the new train module.
    p, x = setup("new", age)
    tree = ast.parse(FILE.read_text())
    tree.body = [
        v
        for v in tree.body
        if (isinstance(v, ast.FunctionDef) and v.name in ("one", "release"))
        or (isinstance(v, ast.Assign) and isinstance(v.targets[0], ast.Name) and v.targets[0].id == "ARMS")
    ]
    ns = dict(encode=p.encode, TRAIN=p.TRAIN, torch=p.torch, replace=replace, np=np, patch=patch)
    exec(compile(tree, str(FILE), "exec"), ns)
    assert ns["ARMS"] == [(64, 0), (128, 0), (256, 0), (256, 64), (256, 128), (256, 192), (0, 0)]
    return p, x, ns["one"]


def collect(age):
    p, x, score = procedure(age)
    m, cfg = p.load()
    folder = R / f"granules_{age}"
    folder.mkdir(exist_ok=True)
    with p.torch.no_grad():
        for j in np.random.default_rng(7226).permutation(144):
            j = int(j)
            dest = folder / f"{j:03d}.npz"
            if dest.exists():
                continue
            z = score(m, cfg, j)
            assert z.shape == (2520, 7, 2) and np.isfinite(z).all()
            if j % 12 == 0:
                e = x.prep(m, cfg, j)
                native = x.replay(m, e, e["theta"], "own")
                assert abs(native[:, 0] - z[:, 0, 0]).mean() < 1e-4
                del e
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, results=z)
            dest.with_suffix(".tmp").replace(dest)
            p.note("complete", age, j)
            gc.collect()
    assert not p.torch.cuda.is_initialized()


def report(age):
    scores = np.array([np.load(R / f"granules_{age}/{j:03d}.npz")["results"] for j in range(144)], dtype=float)
    meta = dict(np.load(REVIEW / "craftax_metadata.npz"))
    labels = dict(np.load(REVIEW / "waking.npz"))
    clock = meta["clock"].astype(int)
    ids = np.broadcast_to(np.arange(len(scores))[:, None], clock.shape)
    late = clock + 1 >= 1265
    repeat = labels["woke"] & labels["had"]
    available = repeat & labels["available"]
    kept = available & (labels["prior"] <= clock // 256 * 256)
    cohorts = dict(
        late=late,
        awake=late & ~meta["sleep"],
        asleep=late & meta["sleep"],
        first=labels["first"],
        repeat=repeat,
        eligible=available,
        kept=kept,
        lost=available & ~kept,
    )
    assert (repeat.sum(), kept.sum(), available.sum()) == (1252, 990, 1214)
    output = dict(age=age)
    if (R / f"forecast_new_{age}").exists():
        _, ref, _ = gather("new", age)
        diff = np.abs(ref[:, 0, :, 0] - scores[:, :, 0, 0])
        assert diff.mean() < 1.0e-4
        output.update(replay_mean=float(diff.mean()), replay_max=float(diff.max()))
    x = scores - scores[:, :, :1]
    dif = np.concatenate([x, x[:, :, 2:6].mean(2, keepdims=True)], 2)
    variants = ["same", "128", "256", "start64", "start128", "start192", "empty", "mean256"]
    for name, use in cohorts.items():
        h = ids[use]
        point = dif[use]
        metrics = output[name] = dict(
            n=int(use.sum()),
            maps=int(len(np.unique(h))),
            nll=estimate([-scores[use, 0, 0]], h)[0],
            cost=dict(zip(variants, estimate(-point[:, :, 0].T, h))),
            odds=dict(zip(variants, estimate(point[:, :, 1].T, h))),
        )
        print(name, metrics["n"], np.round(metrics["cost"]["256"], 6), np.round(metrics["cost"]["mean256"], 6))
    save(f"publication_{age}", output)


if __name__ == "__main__":
    (collect if sys.argv[1] == "collect" else report)(int(sys.argv[2]))
