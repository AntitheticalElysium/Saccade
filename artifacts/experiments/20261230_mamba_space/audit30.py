"""Verify the actual interventions, identical exposure, parameter provenance and scored image denominators."""

import sys, json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from score30_base import OLD, HERE, write, sha
from score29 import result, selection

RUN = HERE / "run"


def audit(label, agent, read=True):
    root = RUN / (label + "-" + agent)
    doc = json.loads((root / "recipe.json").read_text())
    identity = doc["signature"]
    for k, v in identity["code"].items():
        assert v == sha(OLD / k), k
    for k, v in identity["plan"]["implementation"].items():
        assert v == sha(HERE / k), k
    spec = json.loads((HERE / (label + ".json")).read_text())
    arm = identity["arm"]
    for key, value in {**spec["base"], **spec["arms"][agent]}.items():
        assert arm[key] == value
    order = doc["order"]
    intended = json.loads((OLD / "run/study-direct/recipe.json").read_text())
    assert order[:120] == intended["order"] and identity["parent"] == intended["signature"]["parent"]
    n = spec["spec"]["groups"]
    assert n == len(order)
    sessions = Counter(tuple(k) for k in sum(order, []))
    assert min(sessions.values()) == max(sessions.values()) == 1
    alltracks = Counter((g, j) for g, j, m, s in sessions)
    assert set(alltracks.values()) == {3}
    assert 20 not in {g for g, j in alltracks}
    assert len(alltracks) == n * 2
    d = json.loads((root / "trace.json").read_text())
    assert len(d) == n
    for i, row in enumerate(d, 1):
        assert row["updates"] == i * 15 and row["frames"] == i * 5760
        assert np.isfinite(list(row["loss"].values())).all()
    first = d[0]["first"]
    assert first["field"] == 0
    info = dict(
        arm=arm,
        walks=len(alltracks),
        frames=d[-1]["frames"],
        updates=n * 15,
        schedule=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
        first=first,
        seconds=sum(r["seconds"] for r in d),
        peak=max(v["peak"] for v in d),
        last=d[-1]["last"],
        checkpoints={},
    )
    for i in [*spec["keep"], n]:
        path = root / ("latest.pt" if i == n else f"end-{i}.pt")
        info["checkpoints"][i] = sha(path)
    if read:
        for q in [120, n] if n == 480 else [n]:
            member = root.name + ("" if q == n else "-120")
            for m in ("poor", "good", "clean"):
                qfile = f"dev-{member}-{m}"
                doc = json.loads((HERE / (qfile + ".json")).read_text())
                source = doc["header"]
                header = source["source"]
                assert header["checkpoint"] == info["checkpoints"][q] and header["arm"] == arm
                assert all(sha(OLD / k) == v for k, v in header["sources"].items())
                assert (
                    source["trajectory"]
                    == json.loads((OLD / f"dev-study-direct-{m}.json").read_text())["header"][
                        "trajectory"
                    ]
                )
                files = RUN / "evaluation-dev" / member
                with np.load(RUN / (qfile + ".npz")) as table:
                    ncy = 0
                    for j, (g, s) in enumerate(selection("dev")):
                        path = files / f"{m}-{g}-{s}.npz"
                        assert sha(path) == source["paths"][j]
                        with np.load(path) as raw:
                            first_frame = raw["field_full"][0]
                            assert np.count_nonzero(first_frame) == 0
                            actual = raw["surface"] == 4
                            prior = raw["screen"][list(raw["table"]).index("full")]
                            cost = float(prior[:8][actual].sum(dtype=float))
                            assert abs(cost - table["full:return"][j, 1]) < 1.0e-7
                            ncy += int(actual.sum())
                    assert ncy == 6928 and table["full:hit"][:, 0].sum() == 9944
    return info


def run(label, subjects, read=True):
    rows = {}
    for a in subjects:
        x = rows[a] = audit(label, a, read)
        print(a, x["updates"], x["frames"], round(x["seconds"] / 60, 1), round(x["peak"] / 1.0e9, 2))
    assert len({r["schedule"] for r in rows.values()}) == 1
    if label == "development" and len(rows) > 1:
        for metric in ("g1", "scale", "reward", "tsp", "movement", "field", "reward_forecast", "space"):
            assert len({row["first"][metric] for row in rows.values()}) == 1, metric
    if label == "restart" and "warm" in subjects:
        old = json.loads((OLD / "audit_all.json").read_text())["agents"]["direct"]["initial"]
        assert all(
            old[k] == rows["warm"]["first"][k]
            for k in ("g1", "reward", "tsp", "reward_forecast", "field", "scale")
        )
    write(
        "audit_" + label + ("" if read else "_exposure"),
        dict(agents=rows, read=read, source=sha(Path(__file__))),
    )


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2].split(","), len(sys.argv) < 4)
