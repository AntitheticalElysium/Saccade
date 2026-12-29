"""One matched local change to interval uncertainty. Same initial value and derivative at the output."""

import json
from pathlib import Path
from unittest.mock import patch
import math
import sys
from base29 import torch, np, SP, sha, save, HERE, RUN, replacement, GPU
import metric29 as M
import positive29 as A
import physical29 as J
import belief29 as B
from core29 import section
from spatial29 import grid_radius

assert not GPU
eps = 1.0e-7
V = math.exp(-7 + 7 * math.tanh(-1.0 / 7))
slope = V * (1.0 - math.tanh(-1 / 7) ** 2)
bias = math.log(math.expm1(V / 0.001 - eps))
factor = slope * (1 + math.exp(-bias)) / 0.001


def rate(x):
    return 0.001 * (torch.nn.functional.softplus(bias + factor * (x + 1)) + eps)


def builder(which):
    parent = M.build("period")
    if which == "plain":
        return parent

    class Estimate(parent):
        predict = replacement(
            B.Estimate.predict,
            [("risk = torch.exp(-7 + 7 * torch.tanh(raw / 7))", "risk = rate(raw)")],
            rate=rate,
        )

    return Estimate


def real_floor():
    out = []
    # Same exact positions in each comparison. Only uncertainty differs.
    rays = J.rays()
    for g in range(2, 6):
        truth, depth = map(torch.from_numpy, J.raw(g))
        examples = rays[rays[:, 0] == g]
        for j in range(24):
            s, c, t, d = examples[examples[:, 1] == j, 2:].T
            p = truth[j].float()
            vt = A.optics.pack(p, depth[j].float(), torch.zeros_like(p))
            v = SP.view(vt[t])
            r = grid_radius(v, torch.arange(81))[torch.arange(len(s)), d]
            _, z = SP.project(v, SP.point(vt)[s, c, :3])
            r2 = (r * z).double().square()
            n = torch.from_numpy(t - 1 - s).double()
            remaining = [n * 0, n * math.exp(-14), n * 0.001 * eps]
            for kind in ("joint", "local", "scene"):
                with np.load(RUN / f"evaluation-dev/study-{kind}/clean-{g}-{j}.npz") as f:
                    q = torch.from_numpy(f["risk"]).double().cumsum(0)
                    remaining.append(q[t - 1] - q[s])
            with np.load(RUN / f"prior/{g}-{j}-clean.npz") as f:
                q = torch.from_numpy(f["path"]).double()
                remaining.append(0.001 * (q[t - 1] - q[s]))
            u = torch.stack(remaining, 1) + 0.0001
            x = (1 + r2[:, None] / (4 * u)).pow(-2)
            out.append(x)
    a = torch.cat(out).numpy()
    assert a.shape == (9944, 7)
    return dict(
        sequence=["floor", "min_bound", "min_softplus", "joint", "local", "scene", "earlier"],
        average=a.mean(0),
        median=np.median(a, 0),
        p95=np.quantile(a, 0.95, axis=0),
        rows=len(a),
    )


def proof():
    x = torch.tensor(-1.0, dtype=torch.float64, requires_grad=True)
    v = torch.exp(-7 + 7 * torch.tanh(x / 7))
    a = rate(x)
    gap = [
        abs(float((v - a).detach())),
        abs(float(torch.autograd.grad(v, x)[0] - torch.autograd.grad(a, x)[0])),
    ]
    assert max(gap) < 1.0e-16
    floor = real_floor()
    print(gap, floor, flush=True)
    save(
        "scale_proof",
        dict(
            source=sha(__file__), value=V, slope=slope, cut=bias, multiplier=factor, gap=gap, floor=floor
        ),
    )


@torch.no_grad()
def evaluate(h):
    table = {}
    for mode in A.O.MODES:
        vals = []
        for j in range(0, 24, 6):
            data, teacher = A.data([(20, k, mode, 28439) for k in range(j, j + 6)], "all")
            carried = B.initial(6, "cpu", 0)
            total = torch.zeros(6, 6, dtype=torch.float64)
            for i in range(0, 960, 64):
                part = section(data, i, i + 64)
                v = h.predict(carried, part, h.encode(part, i), torch.zeros(6, 64, 256))
                carried = v.after()
                _, q, a, u, _ = B.movement(v, data["pose"][:, : i + 64], teacher[:, : i + 64])
                d = torch.arange(i, i + 64)[:, None] - torch.arange(i + 64)[None, :]
                mask = d >= 65
                square = (q - a).square().sum(-1)
                loss = u.log() + 3 * torch.log1p(square / (4 * u))
                coverage = (square <= 4 * (math.sqrt(20) - 1) * u).float()
                agg = torch.stack(
                    [torch.ones_like(u), a.norm(dim=-1), square.sqrt(), u.sqrt(), coverage, loss], -1
                )
                total += agg[:, mask].double().sum(1)
            vals.append(total[:, 1:] / total[:, :1])
        z = torch.cat(vals).numpy()
        table[mode] = dict(mean=z.mean(0), walk=z)
    return table


def fit(seed):
    trials = {}
    recipe = json.loads((HERE / "scale_proof.json").read_text())
    assert recipe["source"] == sha(__file__)
    for method in ("plain", "positive"):
        with patch.object(B, "Estimate", builder(method)), patch.object(B, "clock", M.ORG):
            torch.manual_seed(seed)
            head = B.Estimate("local")
            if method == "plain":
                head.load_state_dict(
                    torch.load(RUN / f"phase_period_{seed}.pt", map_location="cpu", weights_only=True)
                )
                ref = json.loads((HERE / f"phase_period_{seed}.json").read_text())
                assert A.SPEC == ref["spec"]
            else:
                opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.001)
                for n, group in enumerate(A.ordering(A.SPEC), 1):
                    log = A.steps(head, group, "all", opt)
                    assert np.isfinite(log).all()
                    if n % 20 == 0:
                        print(seed, n, log.mean(0), flush=True)
            table = trials[method] = evaluate(head)
            if method == "plain":
                for m in A.O.MODES:
                    raw = ref["trace"]["120"][m]["all"]["mean"][-1]
                    assert np.allclose(raw[:4], table[m]["mean"][:4], rtol=1.0e-5, atol=1.0e-6)
            else:
                torch.save(head.state_dict(), RUN / f"scale_{seed}.pt")
        print(seed, method, {m: v["mean"].round(5) for m, v in table.items()}, flush=True)
    a, b = [
        np.stack([trials[x][m]["mean"] for m in ("clean", "good", "poor")]) for x in ("plain", "positive")
    ]
    judge = dict(
        log_mean=b[:, 4].mean() < a[:, 4].mean(),
        preserve_log=np.all(b[:, 4] - a[:, 4] < 0.1),
        scale=b[0, 2] <= 0.5 * a[0, 2],
        drift=np.all(b[1:, 1] <= 1.05 * a[1:, 1]),
        clean=b[0, 1] - a[0, 1] <= 0.02,
    )
    save(
        f"scale_{seed}",
        dict(
            code=sha(__file__),
            sources={
                k: sha(HERE / k)
                for k in ("positive29.py", "metric29.py", "belief29.py", "observation29.py", "stats.json")
            },
            spec=A.SPEC,
            seed=seed,
            results=trials,
            judge=judge,
            pass_all=all(judge.values()),
        ),
    )
    print("criteria", judge, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "proof":
        proof()
    else:
        for seed in sys.argv[1:]:
            fit(int(seed))
