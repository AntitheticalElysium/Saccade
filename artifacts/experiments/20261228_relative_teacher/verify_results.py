"""Read-only cross-checks of the two teacher conditions. Can also run after checkout without device caches."""

from pathlib import Path
import json, math, sys
from hashlib import sha256

ROOT = Path(__file__).parent
W = ROOT.parent / "20261228_camera_world"


def read(name, folder=ROOT):
    return json.loads((folder / (name + ".json")).read_text())


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8), (a, b)


def check_teacher(name):
    train = read(name)
    assert train["updates"] == train["current"] == train["history"][-1]["index"] == 1024
    assert train["eye"] == "uniform" and (train["streams"], train["slice"], train["regions"]) == (8, 64, 512)
    assert train["hashes"]["instrument"] == name
    assert train["hashes"]["stream"] == sha256((ROOT / "sensors.py").read_bytes()).hexdigest()
    assert train["hashes"]["routine"] == sha256((ROOT / "trial.py").read_bytes()).hexdigest()
    if name == "command":
        assert train["hashes"]["perceptual_motion"] == read("sensors")["command_source"]
    cal = read(name + "_likelihood")
    fit = set(map(tuple, cal["episodes"]))
    assert len(fit) == 96 and cal["blocks"] == 1440 and cal["calibration_score"] < cal["constant_score"]
    assert all(shard >= 10 for shard, slot in fit)
    assert len([x for x in train["history"] if x["reads"] == 3]) == len(train["history"])
    for suffix, n, samples in [("", 24, 2455), ("72", 72, 7489)]:
        if name == "odometer":
            data = read("odometer-external" + suffix)
            original = read("all_routes" + suffix, W)["results"]
            for role, k, c in [("drift", "intact", "count"), ("accurate", "clean", "clean_count")]:
                test = data[role]
                assert data["conversion"] == 1
                for m in ["new", "any", "g1", "cell", "mae"]:
                    close(test["reference"][m][0], original[k]["both"][m][0])
                close(test[c]["mae"][0], original[k]["count"]["mae"][0])
                verify(test, k, c)
        own = read(name + "-native" + suffix)
        assert own["maps"] == n and own["samples"] == samples
        verify(own["native"], "intact", "count")
        verify(own["native"], "intact", "foreign")
    print(
        name,
        "verified",
        len(fit),
        "calibration worlds",
        train["streams"] * train["slice"] * train["current"],
        "observations",
    )


def verify(d, name, other):
    x, y = d[name], d[other]
    for k in ("new", "any", "mae", "cell", "g1"):
        delta = x[k][0] - y[k][0] if k not in ("g1", "cell") else x[k][0] / y[k][0] - 1
        if k == "g1":
            # The stored ratios use the float32 batch sums. Subtracting the
            # Python ratios of stored averages need not have the same last bit.
            assert abs(d["contrast"][other][k][0] - delta) <= 2 * 2**-23
        else:
            close(d["contrast"][other][k][0], delta)
    assert x["new"][0] <= x["any"][0]
    assert x["new"][1] <= x["new"][0] <= x["new"][2]


if __name__ == "__main__":
    names = sys.argv[1:] or ["odometer", "command"]
    for k in names:
        check_teacher(k)
    if len(names) == 2:
        assert read("odometer_likelihood")["episodes"] == read("command_likelihood")["episodes"]
        assert all(read("sensors")[k]["same_random"] for k in names)
