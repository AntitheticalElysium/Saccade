"""Matched whole-episode estimates, including the two-by-two question about teaching."""

import json, sys
import numpy as np
from score29 import RUN, HERE, boots, result, write

TABLES = ["neither", "scene", "motion", "joint", "local", "direct", "parent"]


def select(label, name, mode):
    return RUN / f"dev-{label}-{name}-{mode}.npz"


def average(x):
    n, s = x.T
    if n.sum() <= 0:
        return None
    return float(s.sum() / n.sum())


def average_ci(x):
    n, s = x.T
    ok = n > 0
    if not ok.any():
        return None
    bag = boots(int(ok.sum()))
    v = (bag @ s[ok]) / (bag @ n[ok])
    return [average(x), *np.percentile(v, [2.5, 97.5]).tolist()]


def crossed(tabs, key):
    a, b, c, d = [tabs[n][key] for n in ("neither", "scene", "motion", "joint")]
    assert (
        np.array_equal(a[:, 0], b[:, 0])
        and np.array_equal(c[:, 0], b[:, 0])
        and np.array_equal(d[:, 0], b[:, 0])
    )
    x = np.stack([a[:, 0], (d[:, 1] - c[:, 1]) - (b[:, 1] - a[:, 1])], 1)
    return dict(
        no_motion_visual_lesson=result(b, a),
        with_motion_visual_lesson=result(d, c),
        no_visual_motion_lesson=result(c, a),
        with_visual_motion_lesson=result(d, b),
        interaction=average_ci(x),
        combined=result(d, a),
    )


def check(label, name, mode):
    p = HERE / f"dev-{label}-{name}-{mode}.json"
    return json.loads(p.read_text())["header"]


def dataset(label, names, mode):
    members = {}
    versions = set()
    for name in names:
        with np.load(select(label, name, mode)) as f:
            members[name] = dict(f)
        h = check(label, name, mode)
        versions.add(h["trajectory"])
    assert len(versions) == 1
    return members


def run(label):
    summary = {}
    for mode in ("poor", "good", "clean"):
        tabs = dataset(label, TABLES, mode)
        main = tabs["joint"]
        scope = summary[mode] = dict()
        scope["effects"] = {
            k: crossed(tabs, k)
            for k in (
                "default:return",
                "default:recent",
                "default:ordinary",
                "reward",
                "full:hit",
                "full:error256",
                "full:error768",
            )
        }
        for name, row in tabs.items():
            data = scope[name] = {}
            for group in [
                "return",
                "ordinary",
                "recent",
                "whole",
                "wall",
                "object",
                "floor",
                "new",
                "middle",
            ]:
                item = "default:" + group
                ref = tabs["parent"]
                values = data[group] = dict(
                    loss=average_ci(row[item]),
                    vs_file=result(row[item], row["file:" + group]),
                    vs_none=result(row[item], row["off:" + group]),
                    vs_parent=result(row[item], ref[item]),
                    vs_previous=result(row[item], ref["earlier:" + group]),
                )
                if "weight:" + group in row:
                    values["vs_weight"] = result(row[item], row["weight:" + group])
                if name == "joint":
                    for x in ("local", "direct", "scene", "motion", "neither"):
                        values["vs_" + x] = result(row[item], tabs[x][item])
            data["reward"] = result(row["reward"], tabs["parent"]["reward"])
            if name != "parent":
                data["address"] = result(row["full:hit"], row["file:hit"])
                data["displacement"] = {
                    lag: result(row[f"full:error{lag}"], row[f"raw:error{lag}"])
                    for lag in (5, 16, 32, 64, 128, 256, 512, 768)
                }
            else:
                data["address"] = result(row["file:hit"], row["exact:hit"])
        checks = scope["joint"]
        scope["go_delta"] = all(checks["return"][n]["relative"][2] < 0 for n in ("vs_none", "vs_weight"))
        scope["helps_hit"] = checks["address"]["difference"][1] > 0
        scope["protect"] = {
            k: checks[k]["vs_parent" if k != "reward" else "relative"]
            for k in ("ordinary", "recent", "reward")
        }
        scope["vs_local"] = dict(
            displacement=result(main["full:error256"], tabs["local"]["full:error256"]),
            hit=result(main["full:hit"], tabs["local"]["full:hit"]),
        )
        print(mode, scope["go_delta"], scope["helps_hit"])
        for name in TABLES:
            x = scope[name]
            print(
                name,
                *[
                    round(v, 6)
                    for v in (
                        x["return"]["loss"][0],
                        x["ordinary"]["loss"][0],
                        x["address"]["left"],
                        x["reward"]["left"],
                    )
                ],
            )
    clean = summary["clean"]["joint"]
    summary["primary"] = dict(
        both=summary["poor"]["go_delta"],
        hit=summary["poor"]["helps_hit"],
        accurate={k: clean[k]["vs_parent"]["relative"][2] <= 0.05 for k in ("ordinary", "recent", "return")},
        reward=clean["reward"]["relative"][2] <= 0.05,
    )
    write("factorial_" + label, summary)


if __name__ == "__main__":
    run(sys.argv[1])
