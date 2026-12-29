"""Read the frozen observers after the data-only intervention using unchanged AP1.6 histories."""

from pathlib import Path
import json, sys, hashlib
from unittest.mock import patch
from base29 import HERE, RUN, SHA, sha, save, TR, torch, GPU, np
import evaluate29 as E
import small29 as L
import silent29 as S
from board29 import load, compute, concise
from score29 import result

KEY = "changed"


def location(key):
    name = "unpaired_" + str(L.KEYS[key])
    doc = json.loads((HERE / (name + ".json")).read_text())
    ck = RUN / (name + ".pt")
    assert doc["state"] == sha(ck) and doc["source"] == sha(HERE / "unpair29.py")
    assert doc["trial"] == sha(HERE / "exposure.json")
    return ck


def setup():
    plan = L.build()
    plan["label"] = KEY
    plan["inputs"]["repaired"] = {k: sha(location(k)) for k in L.KEYS}
    plan["inputs"]["reader"] = sha(__file__)
    return plan


def open_head(config, key, step=None):
    assert config == KEY + ".json" and step is None
    net, _, _, _ = S.open_original("study.json", "parent")
    doc, arm, _ = E.roots(config, key)
    assert doc == setup()
    with patch.object(L, "source", location):
        head = L.head(key)
    return (
        net,
        head.to(L.C.DEV),
        arm,
        hashlib.sha256((sha(location(key)) + SHA + sha(__file__)).encode()).hexdigest(),
    )


def run(key):
    assert GPU
    cfg = setup()
    save(KEY, cfg)
    with patch.object(E, "opened", open_head):
        for m in ("poor", "good", "clean", "gain", "yaw"):
            E.work(KEY + ".json", key, m, cfg["evaluation"]["modes"]["main"], batch=2, reps=4)
            for g, j in E.cases("dev"):
                root = RUN / "evaluation-dev"
                path = root / (KEY + "-" + key) / f"{m}-{g}-{j}.npz"
                with np.load(path) as x, np.load(root / "study-parent" / path.name) as y:
                    for n in ("pose", "eye", "t", "likelihood", "reward"):
                        assert np.array_equal(x[n], y[n]), (key, g, j, m, n)
            print("parent outcome recheck", key, m, flush=True)


def score():
    results = {}
    for key in L.KEYS:
        name = KEY + "-" + key
        tests = results[key] = {}
        checks = json.loads((HERE / f"guard_{name}.json").read_text())
        passed = []
        for m in ("poor", "good", "clean", "gain", "yaw"):
            x, a, _ = load(name, m)
            y, b, _ = load("historical-" + key, m)
            assert a == b
            q = tests[m] = {}
            for field in (
                "default:return",
                "default:ordinary",
                "full:hit",
                "full:error256",
                "full:scale256",
                "full:within256",
            ):
                q[field] = concise(x[field], y[field])
            q["versus_off"] = concise(x["full:return"], x["off:return"])
            q["versus_static"] = concise(x["full:return"], x["weight:return"])
            if m in ("gain", "yaw"):
                passed.extend(
                    [q["default:return"]["relative"][2] < 0, q["versus_off"]["relative"][2] < 0]
                )
            print(
                key,
                m,
                "vs original, off, before and after coverage",
                *[
                    np.round(np.array(q[k]["relative"]) * 100, 2)
                    for k in ("default:return", "versus_off")
                ],
                q["full:within256"]["right"],
                q["full:within256"]["left"],
            )
        tests["generalization"] = all(passed)
        tests["preserved"] = checks["pass"]
    final = all(z["generalization"] and z["preserved"] for z in results.values())
    save("experience_test", dict(versions=results, success=final, source=sha(__file__)))
    print("all criteria", final, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    else:
        for key in sys.argv[1:]:
            run(key)
