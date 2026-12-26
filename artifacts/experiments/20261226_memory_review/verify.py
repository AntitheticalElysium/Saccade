"""Last checks on score support, matched cuts, completed native markers, report links and reviewed sources."""

from pathlib import Path
import math, sys, json, ast, re, subprocess
import numpy as np
from paired import D, G, load, dump


def j(k):
    return json.loads((D / (k + ".json")).read_text())


def main():
    final = "--final" in sys.argv
    done = []
    for n in ("craftax", "maze"):
        source = j("source_" + n)
        for tag, r in source.items():
            assert r["step"] == 2500 * int(tag[-1])
            assert r["frames"] == 1024 * r["step"] and r["seed"] == 1
            if tag.startswith("pilot"):
                assert r["validated"]
            check = r["check"]
            for k, q in check.items():
                if k == "restored_in_memory":
                    continue
                for mism in q["mismatch"]:
                    assert k == "source_sha256" and check["restored_in_memory"][mism]
        for age in (1, 2):
            for z in ["places", "places-today", "rewards", "rewards-today", "motor", "claim1", "claim5"]:
                done.append(f"{n}-{age:02d}-{z}")
            for arm in ("places", "rewards"):
                a = load(n, age, arm)["rows"]
                b = load(n, age, arm, True)["rows"]
                assert np.isfinite(a).all() and np.isfinite(b).all()
                dim = 3 if arm == "places" else 4
                np.testing.assert_array_equal(a[:, :dim], b[:, :dim])
            assert j(f"place_{n}_{age}")["away"]["worlds"] == (144 if n == "craftax" else 96)
        done.extend([n, n + "-claim4", n + "-02-search-motor", n + "-02-search-world"])
        s = j("learning_" + n)
        assert s["frames"] == 5120000 and not any(v for d in s["eye_differences"] for v in d.values())
    done.append("craftax-02-blank")
    absent = [s for s in done if not (G / (s + ".done")).is_file()]
    if final:
        assert not absent, absent
    assert j("exposure")["actual_lessons"] == 2557056
    assert j("first_contact")["counts"]["train"]["mismatch"] == 23
    assert j("regrade_check")["different"] == 0 and j("regrade_check")["independent"] == 144000
    for k in [1, 2]:
        z = j(f"motor_maze_{k}")
        assert z["native_judge"] == ({1: "fresh aim", 2: "earlier aim"}[k])
        assert z["correction"]["old_labels_disagree"] == 3615
        assert z["correction"]["revised"] == 9591 and z["correction"]["legacy"] == 7800
        assert j(f"motor_craftax_{k}")["labels"]["old awake"]["n"] == 1452
        assert j(f"coherent_{k}")["sustained"]["strict"]["n"] == 386
        assert j(f"cue_{k}")["coverage"]["strict"]["n"] == 905
        assert j(f"compatible_{k}")["both"]["n"] == 1810
        z = j(f"paired_{k}")
        for who in ("new", "old"):
            assert z[who]["control_own"]["corr"] > 0.999 and abs(z[who]["control_own"]["late"]) < 0.0005
        for q in ["other", "none"]:
            assert abs(z["new"]["control_" + q]["late"]) < 0.0005
    assert j("historical_motor")["all"]["old"]["n_both"] == 157
    assert [j("historical_motor")["all"][name]["n_both"] for name in ["cue", "direct", "joint1", "joint2"]] == [
        147,
        40,
        5,
        17,
    ]
    assert j("handoff")["matched"] == 772
    assert j("paid_effect")["new"]["repeat"]["n"] == 1042
    assert j("paid_effect")["old"]["repeat"]["n"] == 1042
    assert j("paid_goal_edit")["n"] == 521
    assert j("goal_rewards")["new"]["games"] == j("goal_rewards")["old"]["games"] == 93
    assert j("event_effect")["checks"]["max_before"] == 0
    assert j("event_effect")["rows"]["repeat"]["n"] == 1214
    assert j("surface_coverage")["coverage"]["all"] == [11349, 96]
    assert j("wall_budget")["all"]["n"] == 47847
    assert j("normalization")["heard"]["n"] == 59453
    for key in ["old", "new"]:
        assert j("illumination")[key]["max_empty"] < 0.0001
        assert j("illumination")[key]["max_control"] < 0.0003
    if final:
        assert j("field_use")["reward"]["late"]["maps"] == 72
        vals = j("timing_2_precise")
        assert all(vals["deferred"][k]["motor"]["worst"] == 0 for k in ("command", "reward", "film"))
        assert (D / "RESULTS.md").is_file()
    for path in D.glob("*.json"):
        json.loads(path.read_text(), parse_constant=lambda n: (_ for _ in ()).throw(ValueError((path, n))))
    for path in D.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    links = 0
    bad = []
    for path in D.glob("*.md"):
        for label, url in re.findall(r"\[([^\]]+)\]\(([^)]*)\)", path.read_text()):
            dest = url.split("#")[0]
            if dest and not dest.startswith(("http", "/")):
                links += 1
                if not (path.parent / dest).is_file():
                    bad.append((path.name, dest))
    assert not bad, bad
    conclusion = dict(
        sources=8,
        total_markers=len(done),
        awaiting=absent,
        script_count=len(list(D.glob("*.py"))),
        links_checked=links,
        complete=final,
    )
    print(conclusion)
    if final:
        dump("verified", conclusion)


if __name__ == "__main__":
    main()
