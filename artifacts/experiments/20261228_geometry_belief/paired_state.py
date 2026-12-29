"""Held-out interventions on the whereabouts of objects. A pair only enters after 65 identical frames."""

import torch, numpy as np, sys, json
from pathlib import Path
import twins as V
import decode as P
import further, trajectory
from readout import norm
from evidence import interval

ROOT = Path(__file__).parent
DIR = P.OUT / "counter"


def panel():
    table = []
    for key, y in V.CASES.items():
        proof = json.loads(str(np.load(V.DEST / (key + ".npz"))["review"]))["proof"]
        assert proof["worst_factual"] == 0 and proof["pose_delta"] == 0
        assert "llvmpipe" in proof["renderer"]
        for at, never, ok in zip(y["indices"], y["never"], proof["qualified"]):
            if ok:
                table.append([(y["group"] - 2) * 24 + y["slot"], at, y["i"], y["j"], never])
    return np.array(table, dtype=int).T


def base(tag):
    return np.load(P.OUT / f"read2-{tag}.npz")["pred"]


def fit(tag, y, w):
    k = 2
    x = P.inputs(tag, k, P.GROUPS, extra=further.read if tag == "sketch" else None)
    # Preserve the entire original order. The training and stopping observations are unaltered.
    start = 10 * 24 * 125
    end = 11 * 24 * 125
    alt = x[end:].clone().view(96, 125, -1)
    for key, z in V.CASES.items():
        idx = (z["group"] - 2) * 24 + z["slot"]
        alt[idx, :, :-1] = torch.from_numpy(np.load(V.DEST / f"{key}.npz")[tag])
    expected = base(tag)
    inp = torch.cat([x, alt.flatten(0, 1)])
    pred = []
    for i, seed in enumerate(P.SEEDS):
        both, stats = P.fit(inp, y, w, start, end, seed)
        j, a = np.split(both, 2)
        err = np.abs(j.reshape(96, 125, -1) - expected[i]).max()
        print("restore", tag, seed, err, stats["epochs"], flush=True)
        assert err < 0.0001
        pred.append(a.reshape(96, 125, -1))
    return np.stack(pred)


def evaluate(tag):
    p = base(tag)
    x = np.load(DIR / f"{tag}.npz")["pred"]
    d, _, _ = P.targets([2, 3, 4, 5])
    m, t, i, j, n = panel()
    heads = d["direction"]
    # Positive when the decoder places i closer to i than to j, and j closer to j, in total.
    delta = heads[m, t, i] - heads[m, t, j]

    def preferred(f):
        pr = norm(f[..., 48:66].reshape(2, 96, 125, 6, 3)[..., :2])
        return ((pr[:, m, t, i] - pr[:, m, t, j]) * delta[None]).sum(-1)

    real = preferred(p)
    after = preferred(x)
    ok = lambda a: (a > 1e-7) + 0.5 * (np.abs(a) <= 1e-7)
    balanced = 0.5 * (ok(real) + ok(-after))
    changed = real * after < 0
    both = (real > 1e-7) & (after < -1e-7)
    doc = {}
    for name, keep in [("ever", n == 0), ("never_requested", n > 0), ("all", n >= 0)]:

        def mean(y):
            return interval(y.mean(0)[keep].astype(float), m[keep])

        def rank(z):
            return z[:, keep].mean(1).tolist()

        doc[name] = dict(
            n=int(keep.sum()),
            worlds=len(np.unique(m[keep])),
            untouched=mean(ok(real)),
            counterfactual=mean(ok(-after)),
            balanced=mean(balanced),
            fit_balanced=rank(balanced),
            both=mean(both),
            changed=mean(changed),
            margin=mean((real - after) / 2),
        )
    return doc


def run(arms):
    DIR.mkdir(exist_ok=True)
    _, y, w = P.targets(P.GROUPS)
    for tag in arms:
        file = DIR / f"{tag}.npz"
        if not file.exists():
            if tag == "one":
                # Verified identical at every included observation by twins.produce.
                a = base("one")
            else:
                a = fit(tag, y, w)
            np.savez(file, pred=a)
        doc = evaluate(tag)
        print(tag, doc["never_requested"]["balanced"], doc["all"]["balanced"], flush=True)
    write()


def write():
    summary = {f.stem: evaluate(f.stem) for f in sorted(DIR.glob("*.npz"))}
    (ROOT / "material.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(sys.argv[1:])
