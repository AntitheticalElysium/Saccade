"""Use the earlier simulator audit after collection only. Check exact opportunities in the 512 observed positions."""

import numpy as np
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
sys.path[:0] = [str(ROOT.parent / x) for x in ("20261218_request_audit", "20261219_belief_audit")]
from opportunity import C, D, N, L, gather, jax
import counts

D.DATA = counts.DATA = counts.RUN = RUN
counts.label = lambda g: dict(np.load(RUN / f"logged{g}.npz"))


def replay(g):
    z = dict(np.load(RUN / f"meta{g}.npz"))
    rules = json.loads((RUN / f"batch{g}.json").read_text())["rules"]
    par = L.stack(rules)
    key = jax.random.PRNGKey(21826010 + g)
    _, initial = jax.vmap(C.env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), par)
    keys = jax.vmap(lambda a: jax.random.split(jax.random.split(a, 4)[3], N))(
        jax.random.split(jax.random.fold_in(key, 1), 520)
    )
    mask = z["valid"] & ~z["done"] & ~z["final"]
    acts = z["act"][mask].reshape(N, 520).T
    time = np.where(mask)[1].reshape(N, 520)
    s = initial
    rows = []
    for i in range(0, 520, 40):
        s, (_, info) = gather(s, initial, par, keys[i : i + 40], acts[i : i + 40])
        rows.append({k: np.asarray(v) for k, v in info.items()})
    data = {k: np.concatenate([r[k] for r in rows]).swapaxes(0, 1) for k in rows[0]}
    assert np.array_equal(z["pos"][mask].reshape(N, 520, 2), data["pos"])
    assert np.array_equal(z["done"][np.arange(N)[:, None], time + 1], data["dead"])
    return dict(**data, time=time)


def main():
    out = {}
    for g in range(21, 28):
        path = RUN / f"logged{g}.npz"
        if not path.exists():
            np.savez_compressed(path, **replay(g))
        arr = counts.events(g)
        for w, (z, proof) in arr.items():
            out[w] = {k: v[:512] for k, v in z.items()}
        print(g, flush=True)
    pack = {k: np.stack([v[k] for v in out.values()]) for k in z}
    np.savez_compressed(ROOT / "opportunities.npz", worlds=list(out), **pack)
    table = {}
    for name, sl in [("train", slice(72)), ("test", slice(72, None))]:
        table[name] = {k: dict(count=int(v[sl].sum()), worlds=int(v[sl].any(1).sum())) for k, v in pack.items()}
    print(table)
    (ROOT / "exposure.json").write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
