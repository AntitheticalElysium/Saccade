"""Paired estimates. Resample distinct game episodes. Training branches and all tapes of an episode stay together."""

import json, sys
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "run"
ARMS = ["native", "spatial", "correction"]
DELTA = np.array([[0, 0], [-1, 0], [0, -1], [0, 1], [1, 0]])
PANELS = ["ordinary", "load", "replicate"]
SEEDS = [73034, 94673]


def dump(path, r):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(r, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


@lru_cache(None)
def sample(n):
    rng = np.random.default_rng(101730)
    return rng.multinomial(n, np.ones(n) / n, size=6000).astype(float)


def compare(ep, signals, relative=False):
    # Every value is (numerator,denominator), with up to one vector of rows per episode.
    groups, idx = np.unique(ep, return_inverse=True)

    def total(y):
        return np.bincount(
            idx, weights=np.asarray(y, dtype=float).reshape(len(ep), -1).sum(1), minlength=len(groups)
        )

    terms = np.column_stack([total(term) for pair in signals for term in pair])
    if (terms[:, 1::2].sum(0) == 0).any():
        return None
    point = terms[:, ::2].sum(0) / terms[:, 1::2].sum(0)
    vals = sample(len(groups)) @ terms
    good = (vals[:, 1::2] > 0).all(1)
    draws = vals[good, ::2] / vals[good, 1::2]
    out = {
        "means": point.tolist(),
        "counts": terms[:, 1::2].sum(0).astype(int).tolist(),
        "episodes": int((terms[:, 1::2] > 0).all(1).sum()),
    }
    for i, j, key in [(1, 0, "spatial_native"), (2, 0, "correction_native"), (1, 2, "spatial_correction")]:
        if relative and point[j] == 0:
            continue
        effect = lambda a, b: 100.0 * (a - b) / (b if relative else 1.0)
        ok = draws[:, j] > 0 if relative else np.ones(len(draws), bool)
        out[key] = [
            float(effect(point[i], point[j])),
            *np.quantile(effect(draws[ok, i], draws[ok, j]), [0.025, 0.975]).tolist(),
        ]
    return out


def stack(files):
    d = {}
    for path in files:
        with np.load(path) as data:
            keys = list(data.keys())
            n = len(data[keys[0]])
            for k in keys:
                a = data[k]
                if a.dtype.kind == "f":
                    assert np.isfinite(a).all(), (path, k)
                assert len(a) == n, (path, k)
                d.setdefault(k, []).append(a)
            d.setdefault("seed", []).append(np.full(n, int(path.stem.split("_")[1])))
            d.setdefault("panel", []).append(np.full(n, path.stem.split("_")[2]))
    return {k: np.concatenate(x) for k, x in d.items()}


def interventions(files):
    x = stack(files)
    ep = x["ep"]
    out = {}
    for section in ("real", "factual", "alt", "scene", "bank"):
        target = x["true" if section in ("real", "factual") else "alt"]
        results = {}
        for key, sel in [
            ("all", np.ones(len(ep), bool)),
            ("move", target.any(-1)),
            ("stay", ~target.any(-1)),
        ]:
            counts = []
            for arm in ARMS:
                k = arm + "_" + section + "_"
                hits = (DELTA[x[k + "tok"]] == target).all(-1)
                confident = x[k + "conf"] & hits
                counts.append([int((confident & sel).sum()), int((sel & hits).sum()), int(sel.sum())])
            results[key] = counts
        if section != "real":
            results["mse"] = [float(x[arm + "_" + section + "_mse"].mean()) for arm in ARMS]
            results["effect"] = [float(x[arm + "_" + section + "_effect"].mean()) for arm in ARMS]
        out[section] = results
    move = x["true"].any(-1)
    for arm in ARMS:
        selected = x[arm + "_factual_attention"]
        inverted = x[arm + "_scene_attention"]
        if arm == "native":
            assert np.array_equal(selected, inverted)
        out[arm + "_conditional_attention"] = {}
        for label, mask in [("move", move), ("stay", ~move)]:
            q = np.where(mask[:, None, None, None], selected, inverted)
            out[arm + "_conditional_attention"][label] = dict(
                shifted_then_screen_per_layer=q.mean((0, 2)).tolist(),
                shifted_then_screen_by_head=q.mean(0).tolist(),
            )
    return out


def trajectories(x, selection):
    ids = np.flatnonzero(selection)
    idx = ids[np.lexsort(tuple(x[k][ids] for k in ("h", "driver", "seed", "episode")))].reshape(-1, 32)
    assert (x["h"][idx] == np.arange(1, 33)).all()
    for k in ("episode", "seed", "driver"):
        assert (x[k][idx] == x[k][idx[:, 0], None]).all()
    return idx


def metrics(x, idx, name, horizon, extra=True):
    take = idx[:, :horizon]
    field = lambda k: x[k][take]
    observed = lambda k: field(name + "_" + k)
    step = field("step")
    sensor = field("actual")
    eq = lambda a, b: (a == b).all(-1)
    match = eq(step, sensor)
    token, classes = [DELTA[observed(k)] for k in ("tok", "cls")]
    tok, cls = eq(token, step), eq(classes, step)
    confident = tok & observed("conf")
    both = tok & cls
    valid = field("valid")
    pose = field("pose") & valid
    path = field("path") & valid
    alive = (field("ended").cumsum(1) - field("ended") == 0) & valid
    assert np.array_equal(eq(step.cumsum(1), sensor.cumsum(1)), field("pose"))
    assert np.array_equal(match.cumprod(1).astype(bool), field("path"))
    end = valid[:, -1]
    committed = step.sum(1)
    te = token.sum(1)
    ce = classes.sum(1)
    right = eq(te, committed) & eq(ce, committed)
    out = {}

    def add(key, y, m=valid):
        out[key] = (y * m, m)

    add("both_end", right, end)
    add("both_perfect", both.all(1), end)
    add("token_perfect", tok.all(1), end)
    add("both_frame", both)
    add("game_end", pose[:, -1], end)
    add("game_path", path[:, -1], end)
    add("realized_motion", match)
    add("eye_camera", tok)
    add("terrain_camera", cls)
    add("confident", confident)
    add("off_record", both, valid & ~match)
    add("preterminal", both, alive)
    add("preterminal_end", right, alive[:, -1])
    add("ever_ended", field("ended").any(1), end)
    add("end_camera_error", np.linalg.norm(te - committed, axis=1), end)
    add("scene_game_end", eq(te, sensor.sum(1)) & eq(ce, sensor.sum(1)), end)
    add("recorded_step", both, valid & match)
    add("camera_moves", both, valid & step.any(2))
    add("camera_stays", both, valid & ~step.any(2))
    add("rgb_all", observed("rgb"))
    if not extra:
        return out
    for k in ("rgb", "fine"):
        add(k, observed(k), pose)
    add("rgb_path", observed("rgb"), path)
    add("reward_nll", observed("reward"), path)
    add("terrain", observed("correct") / 63.0, pose)
    out["remembered"] = (observed("known") * valid, field("archive") * valid)
    for group in ("mob", "new", "appeared", "vanished", "archive", "changed"):
        out[group + "_rgb"] = (observed(group + "_rgb") * pose, field(group) * pose)
    real = "spatial_real_" if name == "spatial" else "native_real_"
    aa, bb = [DELTA[field(real + k)] for k in ("tok", "cls")]
    add("real_both_end", eq(aa.sum(1), sensor.sum(1)) & eq(bb.sum(1), sensor.sum(1)), end)
    add("real_both", eq(aa, sensor) & eq(bb, sensor))
    return out


def result(x, h, policy, extra=True, **where):
    own = policy == "own"
    select = x["policy"] == ("sample" if own else policy)
    for k, v in where.items():
        select &= np.isin(x[k], v)
    if not select.any():
        return {}
    selection = [trajectories(x, select & (x["driver"] == arm) if own else select) for arm in ARMS]
    idx = selection[0]
    ep = x["episode"][idx[:, 0]]
    assert all(
        np.array_equal(x["episode"][i], x["episode"][idx]) and np.array_equal(x["seed"][i], x["seed"][idx])
        for i in selection
    )
    if policy == "engine":
        keep = x["valid"][idx[:, 0]]
        selection = [i[keep] for i in selection]
        ep = ep[keep]
    if not len(ep):
        return {}
    results = [metrics(x, ii, arm, h, extra and not own) for arm, ii in zip(ARMS, selection)]
    return {
        name: compare(
            ep, [r[name] for r in results], relative=("rgb" in name or name in ("fine", "reward_nll"))
        )
        for name in results[0]
    }


def analyse(paths, write):
    x = stack(paths)
    out = {}
    for h in (15, 32):
        data = {policy: result(x, h, policy) for policy in ("sample", "own", "record", "engine")}
        for field, values in [("panel", PANELS), ("seed", SEEDS), ("driver", ARMS)]:
            for v in values:
                data[str(v)] = result(x, h, "sample", extra=False, **{field: v})
        data["uncorrected_drivers"] = result(x, h, "sample", extra=False, driver=["native", "spatial"])
        data["DEV"] = result(x, h, "sample", panel=["ordinary", "load"])
        data["heavy"] = result(x, h, "sample", panel=["load", "replicate"])
        for key in ("sample", "own", "record", "engine"):
            if data[key]:
                m = data[key]["both_end"]
                if m:
                    print(
                        h,
                        key,
                        "scene and bank",
                        np.round(m["means"], 4),
                        "spatial Δ",
                        np.round(m["spatial_native"], 2),
                        "correction Δ",
                        np.round(m["correction_native"], 2),
                        "N",
                        m["counts"][0],
                    )
        out[str(h)] = data
    dump(write, out)


def main():
    partial = "--partial" in sys.argv
    screens = sorted(ROOT.glob("intervention_*_280.npz"))
    if screens:
        out = {"all": interventions(screens)}
        for p in screens:
            out[p.stem] = interventions([p])
        dump(ROOT / ("screen_progress.json" if partial else "screens.json"), out)
        print("alternative step", out["all"]["alt"]["all"])
    paths = sorted(ROOT.glob("dream_*_*.npz"))
    if not partial:
        assert len(screens) == 2 and len(paths) == 6
    if paths:
        analyse(paths, ROOT / ("progress.json" if partial else "results.json"))


if __name__ == "__main__":
    main()
