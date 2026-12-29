"""Within-walk uncertainty about what a private state adds to the exact same observations."""

from score30_base import HERE, sha, write
from score29 import boots, ci
import json, sys
import numpy as np

ROOT = HERE / "run"
MODES = ("clean", "good", "poor")
DELAYS = (16, 64, 256)
MEASURES = ("correction", "position", "log_size")


def take(y):
    assert len(y) == 96 and np.isfinite(y).all()
    return [y.mean(), *ci(boots(96) @ y / 96)]


def load(name, detail):
    key = ROOT / ("ridge_" + name + ".npz")
    table = json.loads((HERE / ("ridge_" + name + ".json")).read_text())
    assert table["data"] == sha(key)
    with np.load(key) as v:
        target = v["target"]
        got = {k: v[k] for k in v.files if k not in ("body", "target")}
        obs = v["body"]
    assert np.allclose(target[..., :6] + obs, target[..., 6:12], atol=2e-6)
    if detail:
        sub = ROOT / f"component_{name}.npz"
        compare = json.loads((HERE / f"component_{name}.json").read_text())
        assert compare["responses"] == sha(sub)
        with np.load(sub) as f:
            for field in ("long", "runner"):
                got[field] = f[field]
    data = {}

    def metric(value):
        err = value - target
        norms = np.linalg.norm(err[..., :12].reshape(96, 3, 12, 6, 2), axis=-1)
        size = (err[..., 12:]) ** 2
        return np.concatenate([norms, size], -1).mean(2)

    for k in got:
        data[k] = metric(got[k])
        if k in table["score"]:
            for j, m in enumerate(MODES):
                assert np.allclose(
                    data[k][:, j].mean(0), table["score"][k][m]["average"], atol=1.0e-6
                )
    data["body"] = metric(
        np.concatenate([np.zeros_like(obs), obs, np.zeros_like(obs[..., :3])], -1)
    )
    return target, data


def compare(records):
    contrasts = {}
    for who, after in records.items():
        for other in (
            "body",
            "current",
            "carry",
            "h",
            "random_carry",
            "random_long",
            "random_runner",
        ):
            if who.startswith("random") or other not in records or who == other:
                continue
            out = after - records[other]
            cols = {}
            for i, kind in enumerate(MEASURES):
                if other == "body" and kind == "log_size":
                    continue
                for t, dt in enumerate(DELAYS):
                    cols[kind + "_" + str(dt)] = {
                        m: take(out[:, u, 3 * i + t]) for u, m in enumerate(MODES)
                    }
            contrasts[who + "-" + other] = cols
    return contrasts


if __name__ == "__main__":
    who = sys.argv[1:]
    detail = "--heads" in who
    if detail:
        who.remove("--heads")
    x = {k: load(k, detail) for k in who}
    out = {}
    for k, (target, data) in x.items():
        assert np.array_equal(target, x[who[0]][0])
        if k == "parent" and "reservoir" in x:
            data.update({"random_" + n: v for n, v in x["reservoir"][1].items()})
        out[k] = compare(data)
        print(
            k,
            "severe, cm vs fresh",
            [
                (
                    lag,
                    np.round(out[k]["carry-current"]["position_" + str(lag)]["poor"], 4)
                    * 100,
                )
                for lag in DELAYS
            ],
        )
    write(
        "matrix_comparison" + ("_heads" if detail else ""),
        dict(run=sha(__file__), reading=out),
    )
