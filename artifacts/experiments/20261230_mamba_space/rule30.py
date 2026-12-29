"""Test the computational content of the small update at fixed initialization and full re-fitting."""

import sys, json, time
from unittest.mock import patch
from base30 import B, C, D, RUN, HERE, OLD, GPU, torch, np, save, sha, T

assert not GPU
import positive29 as A
import metric29 as K
import physical29 as J
import score29 as S
from factor29 import average_ci
from validate_score import Reading


def add(old, k, z, g):
    return old[:, None] + (z.mT @ k).cumsum(1)


def latest(old, k, z, g):
    return z.mT @ k


def together(old, k, z, g):
    active = (g > 0).float()
    scale = active / active.sum(-1, keepdim=True).clamp_min(1.0)
    return B.blocked(old, k, z.sum(2, keepdim=True) * scale[..., None], g.sum(2, keepdim=True) * scale)


OPERATIONS = dict(original=B.blocked, add=add, last=latest, unbound=together)


class Observer(K.build("period")):
    def __init__(self):
        super().__init__("local")
        self.kind = "original"

    def predict(self, carry, data, sense, hidden):
        return super().predict(carry, data, sense, hidden, operation=OPERATIONS[self.kind])


def fit(seed, name):
    torch.manual_seed(seed)
    head = Observer()
    head.kind = name
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.001)
    spec = A.SPEC
    start = T.digest(head.parameters())
    tic = time.monotonic()
    trace = []
    for i, rows in enumerate(A.ordering(spec), 1):
        v = A.steps(head, rows, "all", optimizer)
        assert np.isfinite(v).all()
        trace.append(v.mean(0))
        if i % 40 == 0:
            print(name, seed, i, round(time.monotonic() - tic, 1), v.mean(0), flush=True)
    path = RUN / f"rule-{name}-{seed}.pt"
    state = head.state_dict()
    if name == "original":
        prev = json.loads((OLD / f"phase_period_{seed}.json").read_text())
        earlier = torch.load(D.RUN / f"phase_period_{seed}.pt", weights_only=True, map_location="cpu")
        assert np.array_equal(np.array(trace), np.array(prev["fit"])), np.max(
            abs(np.array(trace) - prev["fit"])
        )
        assert all(torch.equal(value, earlier[k]) for k, value in state.items())
    torch.save(state, path)
    return dict(start=start, weights=sha(path), trace=trace, source=sha(__file__))


def train(seed):
    doc = {}
    for name in OPERATIONS:
        with patch.object(B, "clock", K.ORG):
            doc[name] = fit(seed, name)
        assert len({v["start"] for v in doc.values()}) == 1
        save("rule_train_" + str(seed), doc)


def estimate(net, x):
    n = x["pose"].shape[0]
    state = B.initial(n, "cpu", 0)
    y = []
    for t in range(0, 1001, 64):
        s = C.section(x, t, t + 64)
        k = net.predict(state, s, net.encode(s, t), torch.zeros(n, s["pose"].shape[1], 256))
        y.append(k.prior())
        state = k.after()
    return (torch.cat(y, 1) * K.weight(net.alpha)).numpy()


def measure(rows, field, lens, truth, views, selection, g, j):
    d = Reading(pose=lens, field_full=field)
    a = J.address(g, j, d)
    costs = dict(hit=a["full"], raw_hit=a["file"])
    q = J.relation(g, j, d, selection)
    for label, val in q.items():
        for term in ("full_gone", "full_later", "file", "full_ray_later", "full_ray_gone"):
            costs[label + "_" + term] = val[term]
    now = np.arange(16, 1001, 11)
    for age in [16, 64, 256, 768]:
        t = now[now >= age]
        s = t - age
        measured = lens[s, :2] - lens[t, :2]
        true = J.turn(lens[t, 2] - truth[t, 2], truth[s, :2] - truth[t, :2])
        d = np.einsum("nij,nj->ni", field[t], J.dates[s] - J.dates[t])
        costs["raw" + str(age)] = np.array([1, J.norm(measured - true).mean()])
        costs["lag" + str(age)] = np.array([1, J.norm(measured + d - true).mean()])
    rows.append(costs)


@torch.no_grad()
def replay(seed, base, method):
    tag = method if base == method else method + "_test"
    path = RUN / f"rule-{base}-{seed}.pt"
    assert sha(path) == json.loads((HERE / f"rule_train_{seed}.json").read_text())[base]["weights"]
    with patch.object(B, "clock", K.ORG):
        h = Observer()
        h.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        h.eval()
        h.kind = method
        for mode in ("poor", "good", "clean"):
            rows = []
            for g in range(2, 6):
                y = C.load(g, mode, 28439)
                correct = C.load(g, "clean", 28439)["pose"].numpy()
                outputs = estimate(h, y)
                for j in range(24):
                    measure(
                        rows,
                        outputs[j].astype(float),
                        y["pose"][j].numpy().astype(float),
                        correct[j].astype(float),
                        None,
                        y["selected"][j].numpy(),
                        g,
                        j,
                    )
            result = {k: np.stack([z[k] for z in rows]) for k in rows[0]}
            assert result["hit"][:, 0].sum() == 9944
            np.savez(RUN / f"rule-{tag}-{seed}-{mode}.npz", **result)
            print(
                seed, tag, mode, average_ci(result["lag256"])[0], average_ci(result["hit"])[0], flush=True
            )


def summary():
    out = {}
    for mode in ("poor", "good", "clean"):
        combined = out[mode] = {}
        for seed in (1381, 2227, "pooled"):
            seen = {}
            for name in [*OPERATIONS, "add_test", "last_test", "unbound_test"]:
                ids = (seed,) if seed != "pooled" else (1381, 2227)
                tables = []
                for i in ids:
                    with np.load(RUN / f"rule-{name}-{i}-{mode}.npz") as f:
                        tables.append(dict(f))
                seen[name] = {k: np.mean([z[k] for z in tables], axis=0) for k in tables[0]}
            report = combined[seed] = {}
            for name, row in seen.items():
                report[name] = dict(
                    point=S.result(row["hit"], row["raw_hit"]),
                    relative=S.result(row["lag256"], row["raw256"]),
                    hidden=S.result(row["distinct_full_later"], row["distinct_full_gone"]),
                    vs_base={
                        k: S.result(row[k], seen["original"][k])
                        for k in (
                            "lag16",
                            "lag64",
                            "lag256",
                            "lag768",
                            "hit",
                            "all_full_later",
                            "distinct_full_later",
                        )
                    },
                )
    save("rules", out)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job.isnumeric():
            train(int(job))
        elif job == "report":
            for seed in (1381, 2227):
                for op in OPERATIONS:
                    replay(seed, op, op)
                    if op != "original":
                        replay(seed, "original", op)
            summary()
