"""Apply the original thresholds to further matched checks. No re-selection of models or walks."""

import json
from pathlib import Path
import sys
import numpy as np
from score29 import result, write, digest, HERE, RUN
from functools import lru_cache

VALID = ("poor", "good", "clean")
EXTRA = ("gain", "yaw")
UNALTERED = "study-parent"


@lru_cache(maxsize=16)
def load(name, sensor):
    stem = f"dev-{name}-{sensor}"
    doc = json.loads((HERE / f"{stem}.json").read_text())["header"]
    assert (
        doc["source"]["draws"] == 4 and doc["source"]["batch"] == 2 and doc["source"]["regime"] == sensor
    )
    assert all(digest(HERE / k) == v for k, v in doc["source"]["sources"].items())
    with np.load(RUN / (stem + ".npz")) as f:
        d = dict(f)
    assert d["default:return"][:, 0].sum() == 6928 and d["file:hit"][:, 0].sum() == 9944
    return d, doc["trajectory"], doc["source"]["checkpoint"]


def concise(a, b):
    total = result(a, b)
    return {
        k: v
        for k, v in total.items()
        if k in ("cases", "left", "right", "difference", "relative", "smaller", "larger")
    }


def compute(agent, mode):
    x, h, ck = load(agent, mode)
    parent, p, world = load(UNALTERED, mode)
    assert h == p
    if agent.startswith("silent-"):
        assert np.array_equal(x["reward"], parent["reward"])
    ans = dict(checkpoint=ck, evidence=h, parent=world)

    def against(a, b):
        if a not in x or b not in x:
            return None
        return concise(x[a], x[b])

    for typ in ("return", "ordinary", "recent", "whole", "object", "wall"):
        k = "default:" + typ
        ans[typ] = dict(
            parent=concise(x[k], parent[k]),
            earlier_parent=concise(x[k], parent["earlier:" + typ]),
            noise_only=against(k, "weight:" + typ),
            file=against(k, "file:" + typ),
            off=against(k, "off:" + typ),
        )
    ans["reward"] = dict(
        parent=concise(x["reward"], parent["reward"]), paid=concise(x["paid"], parent["paid"])
    )
    if "full:hit" in x:
        ans["address"] = against("full:hit", "file:hit")
        ans["displacement"] = {
            k: against("full:error" + str(k), "raw:error" + str(k)) for k in (16, 64, 256, 768)
        }
        ans["later"] = against("all:full_later", "all:full_gone")
    return ans


def main(agent, sensors):
    out = {m: compute(agent, m) for m in sensors}
    for m, v in out.items():
        fmt = lambda q: np.round(100 * np.asarray(q["relative"]), 2).tolist()
        print(
            agent,
            m,
            "returns, ordinary, reward vs AP1.6",
            *(fmt(v[k]["parent"]) for k in ("return", "ordinary", "reward")),
            flush=True,
        )
    if all(m in out for m in VALID):
        upper = {
            m + "-" + k: out[m][k]["parent"]["relative"][2]
            for m in VALID
            for k in ("ordinary", "recent", "reward", "return")
            if k != "return" or m == "clean"
        }
        out["limits"] = upper
        out["passed_protection"] = all(v <= 0.05 for v in upper.values())
        y = out["poor"]["return"]
        if y["noise_only"] is not None:
            out["helped_location"] = out["poor"]["address"]["difference"][1] > 0
            out["helped_view"] = all(y[n]["relative"][2] < 0 for n in ["noise_only", "off"])
            out["pass"] = out["passed_protection"] and out["helped_location"] and out["helped_view"]
            print(
                "full screen",
                out["pass"],
                "failures",
                [(k, round(v, 4)) for k, v in upper.items() if v > 0.05],
                flush=True,
            )
    out["source"] = digest(Path(__file__))
    write("guard_" + agent, out)


if __name__ == "__main__":
    for name in sys.argv[1].split(","):
        main(name, sys.argv[2].split(",") if len(sys.argv) > 2 else VALID)
