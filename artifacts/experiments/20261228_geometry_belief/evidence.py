"""How much is physically identifiable in one visit? A deliberately simple nonlinear calibration."""

from alignment import *
from torch import nn
import torch.nn.functional as F
from collections import defaultdict
import hashlib, copy

SEEDS = [120, 271]


def load(groups, condition, source):
    rows = defaultdict(list)
    for g in groups:
        meta = labels(g)
        with np.load(FILES / f"{g}.npz") as v:
            for k in range(5) if g in FIT else [7]:
                prefix = f"{condition}_{k}_"
                i = v[prefix + "sample"]
                for name, q in meta.items():
                    rows[name].append(q[i])
                rows["error"].append(v[prefix + "error"])
                rows["features"].append(v[prefix + source])
    out = {k: torch.as_tensor(np.concatenate(v)) for k, v in rows.items()}
    assert torch.isfinite(out["features"]).all()
    return out


def build():
    return nn.Sequential(
        nn.Linear(84, 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, 48),
        nn.SiLU(),
        nn.Linear(48, 2),
    )


def fit(data, monitor, seed, steps=24):
    torch.manual_seed(seed)
    x, y = [data[k].flatten(0, 1) for k in ("features", "error")]
    a, b = x.mean(0), x.std(0).clamp_min(0.005)

    def normalize(u):
        return ((u - a) / b).clip(-6, 6)

    x = normalize(x)
    xx = normalize(monitor["features"][monitor["kind"] == 0])
    yy = monitor["error"][monitor["kind"] == 0]
    m = build()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.015)
    bench, tape = None, []
    for epoch in range(steps):
        for take in torch.randperm(len(x)).split(1024):
            loss = (m(x[take]) + y[take]).square().sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            tape.append((m(xx) + yy).square().sum(-1).mean().item())
        if min(tape) == tape[-1]:
            bench = copy.deepcopy(m.state_dict())
        opt.param_groups[0]["lr"] = 0.0001 + 0.00095 * (1 + np.cos(np.pi * (epoch + 1) / steps))
    return dict(a=a, b=b, seed=seed, m=bench, early=tape)


@torch.no_grad()
def guess(q, saved):
    x = q["features"]
    m = build()
    m.load_state_dict(saved["m"])
    return m(((x - saved["a"]) / saved["b"]).clip(-6, 6))


def interval(z, maze, mask=None):
    w, n = np.unique(np.asarray(maze), return_inverse=True)
    r = np.random.default_rng(472).integers(0, len(w), (3000, len(w)))
    if mask is None:
        mask = np.ones_like(z)
    assert mask.shape == z.shape
    count = np.bincount(n, weights=mask.reshape(len(n), -1).sum(1))
    err = np.bincount(n, weights=(mask * z).reshape(len(n), -1).sum(1))
    draws = err[r].sum(1) / count[r].sum(1).clip(min=1.0)
    return [float(err.sum() / max(1, count.sum())), *np.quantile(draws, [0.025, 0.975]).tolist()]


def metrics(q, y, case=0):
    idx = q["kind"].numpy() == case
    assert idx.any()
    d = {k: v.numpy()[idx] for k, v in q.items() if k not in ["features"]}
    maze = d["g"] * 24 + d["j"]
    p = np.asarray(y)[:, idx]
    norm = lambda z: np.linalg.norm(z, axis=-1)
    dist = lambda z: norm(z[..., 0, :] - z[..., 1, :])
    e = d["error"]
    net = norm(e + p)
    raw = norm(e)
    joint = norm(e + p.mean(-2, keepdims=True))
    perfect = norm(e - e.mean(-2, keepdims=True))
    bias = np.abs(dist(d["relation"] + e) - dist(d["relation"]))
    revised = np.abs(dist(d["relation"] + e + p) - dist(d["relation"]))
    z = {
        "events": int(idx.sum()),
        "worlds": len(np.unique(maze)),
        "raw": interval(raw, maze),
        "mean": interval(net.mean(0), maze),
        "RMS": np.sqrt((net**2).mean((1, 2))).tolist(),
        "common_RMS": float(np.sqrt((joint**2).mean())),
        "file_RMS": float(np.sqrt((raw**2).mean())),
        "best_shift_RMS": float(np.sqrt((perfect**2).mean())),
        "mse_gain": interval(raw**2 - (net**2).mean(0), maze),
        "mse_gain_vs_shared": interval((joint**2 - net**2).mean(0), maze),
        "distance_raw": interval(bias, maze),
        "distance_changed": interval(revised.mean(0), maze),
        "distance_gain": interval(bias - revised.mean(0), maze),
    }
    return z


def files(source, seed):
    return FILES / f"support-{source}-{seed}.pt"


def run():
    start = time.monotonic()
    results = {}
    for source in ["correct", "estimated"]:
        a = load(FIT, "mixed", source)
        m = load(EARLY, "independent", source)
        probes = []
        for k in SEEDS:
            w = fit(a, m, k)
            print(
                source,
                k,
                np.argmin(w["early"]) + 1,
                min(w["early"]),
                round(time.monotonic() - start, 2),
                flush=True,
            )
            torch.save(w, files(source, k))
            probes.append(w)
        del a, m
        reports = results[source] = {}
        for case in ["independent", "one", "common", "clean", "wrong"]:
            dev = load(DEV, case, source)
            y = torch.stack([guess(dev, t) for t in probes])
            for c in range(3 if case == "independent" else 1):
                r = metrics(dev, y, c)
                reports[f"{case}_{c}"] = r
                print(
                    source,
                    case,
                    c,
                    r["events"],
                    round(r["raw"][0], 3),
                    round(r["mean"][0], 3),
                    round(r["distance_gain"][0], 4),
                    flush=True,
                )
    (ROOT / "immediate.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    run()
