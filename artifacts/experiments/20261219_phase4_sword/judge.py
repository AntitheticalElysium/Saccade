"""Common denominators, horizon-level scores and paired uncertainty over distinct DEV games."""

from pathlib import Path
import numpy as np, json, sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "20261219_phase4"))
from grade import estimates


def evaluate(d, h):
    x = {
        k: v[:, :, :h]
        for k, v in d.items()
        if k not in ["exo", "ids", "realend", "real_reward", "realalive", "actual"]
    }
    alive = x["alive"]
    alive_r = d["realalive"][:, :h]

    def dist(v):
        return np.sqrt(v.astype(float).mean(2)).mean(1)

    energy = dist(x["err"]) - 0.5 * dist(x["spread"])
    common = x["valid"].all(1)

    def norm(v):
        return np.sqrt(np.sum(v * common[:, None], 2) / common.sum(1, keepdims=True)).mean(1)

    r = x["reward"].sum(2)
    expected = d["real_reward"][:, :h].sum(1)
    re = d["realend"][:, h - 1]
    dead = x["end"][:, :, -1]
    actual = (d["actual"][:, :h] > 0).sum(-1)
    counts = (x["species"] > 0).sum(-1)
    return dict(
        energy=energy,
        pair_spread=dist(x["spread"]),
        visual=norm(x["visual"]) - 0.5 * norm(x["pair"]),
        energy_draw1=np.sqrt(x["err"][:, 0].mean(1)) - 0.5 * dist(x["spread"]),
        energy_draw2=np.sqrt(x["err"][:, 1].mean(1)) - 0.5 * dist(x["spread"]),
        position=(x["move_error"] * x["valid"]).sum((1, 2)) / x["valid"].sum((1, 2)),
        diverged=((x["move_error"] > 0) & x["valid"]).any(2).mean(1),
        terminal=dead.mean(1),
        real_terminal=re.astype(float),
        terminal_brier=(dead[:, 0].astype(float) - re) * (dead[:, 1].astype(float) - re),
        return_mean=r.mean(1),
        real_return=expected,
        return_error=np.abs(r.mean(1) - expected),
        return_crps=np.abs(r - expected[:, None]).mean(1) - 0.5 * np.abs(r[:, 0] - r[:, 1]),
        negative=(x["reward"] < -0.05).any(2).mean(1),
        positive=(x["reward"] > 0.45).any(2).mean(1),
        mobs=(counts * alive).sum((1, 2)) / alive.sum((1, 2)),
        mobs_last=counts[:, :, -1].mean(1)
        if h == 1
        else (counts[:, :, h // 2 :] * alive[:, :, h // 2 :]).sum((1, 2))
        / alive[:, :, h // 2 :].sum((1, 2)).clip(1),
        true_mobs=(actual * alive_r).sum(1) / alive_r.sum(1),
        mob_error=(np.abs(counts - actual[:, None]) * x["valid"]).sum((1, 2)) / x["valid"].sum((1, 2)),
    )


def compare():
    arms = ["start", "real", "sword"]
    runs = {a: dict(np.load(root / f"roll_{a}.npz")) for a in arms}
    drift = {}
    ref = runs["start"]
    for v in runs.values():
        for k in ["ids", "exo", "actual", "realend", "real_reward", "realalive"]:
            assert np.array_equal(v[k], ref[k]), k
        assert np.all(v["valid"][:, :, 0]) and np.isfinite(v["err"]).all()
    for label, use in [("exogenous", ref["exo"]), ("policy", ~ref["exo"])]:
        tab = {}
        for h in [1, 4, 8, 15, 32]:
            data = {k: evaluate(v, h) for k, v in runs.items()}
            means = {a: {k: float(y[use].mean()) for k, y in r.items()} for a, r in data.items()}
            scores = {}
            for b in ["real", "start"]:
                for k, v in data["sword"].items():
                    scores[k + "_" + b] = (v - data[b][k])[use]
            comp = estimates(ref["ids"][use], scores)
            tab[h] = dict(mean=means, difference=comp)
            print(label, h, *(round(means[k]["energy"], 6) for k in arms), np.round(comp["energy_real"], 7))
        drift[label] = tab
    (root / "dreams.json").write_text(json.dumps(drift, indent=1) + "\n")


def native():
    raw = np.load(root / "native_start.npz")
    vals = raw["loss"].astype(float)

    def scores(what):
        return {k: what[:, i] for i, k in enumerate(["physical", "fine", "light", "g1"])}

    def pct(data):
        keys = list(data)
        a, b = (np.stack([q[i] for q in data.values()], axis=1) for i in [0, 1])
        rng = np.random.default_rng(5873)
        votes = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), 10000)
        d = 100 * ((votes @ a) / (votes @ b) - 1)
        return dict(
            zip(
                keys,
                np.vstack(
                    [
                        a.mean(0),
                        b.mean(0),
                        100 * (a.mean(0) / b.mean(0) - 1),
                        np.quantile(d, [0.025, 0.975], axis=0),
                    ]
                ).T.tolist(),
            )
        )

    out = {}
    keep, alt = [scores(vals[:, i, 8:].mean(1)) for i in [1, 3]]
    out["routing"] = pct({k: (alt[k], v) for k, v in keep.items()})
    print("routing", out["routing"])
    if (root / "native_real.npz").exists():
        r = {k: np.load(root / f"native_{k}.npz")["loss"].astype(float) for k in ["start", "sword", "real"]}
        for label, get in [
            ("ordinary", lambda v: v[:, :2, 8:].mean((1, 2))),
            ("matched", lambda v: v[:, 1, 6::8].mean(1)),
            ("reconstructed", lambda v: v[:, 2, 6::8].mean(1)),
        ]:
            data = {k: scores(get(v)) for k, v in r.items()}
            out[label] = pct(
                {k + "_" + a: (v, data[a][k]) for k, v in data["sword"].items() for a in ["start", "real"]}
            )
            print(label, out[label]["g1_real"])
    (root / "real_history.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        globals()[task]()
