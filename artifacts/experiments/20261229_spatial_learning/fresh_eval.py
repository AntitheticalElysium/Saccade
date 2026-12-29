"""Frozen benchmark for unwatched episodes. Keep the new worlds segregated from existing training/test paths."""

import sys
import json, time
from pathlib import Path
from base29 import TR, HERE, RUN, GPU, sha, torch, np, save
from sharing29 import check
import fresh_data as X
import evaluate29 as E
import silent29 as S
import small29 as L

WORLD = "study-parent"
CANDIDATE = ("historical-period1", "historical-period2")
FITS = (
    WORLD,
    *CANDIDATE,
    "silent-period1",
    "silent-period2",
    "study-joint",
    "study-local",
    "study-direct",
)


def open_case(name):
    assert name in FITS
    group, agent = name.split("-", 1)
    f = {"study": E.opened, "historical": L.loaded, "silent": S.opened}[group]
    return f(group + ".json", agent)


def conditions(name):
    return ["file", "off"] if name == WORLD else ["full", "weight", "file", "off"]


def receipt():
    return {
        k: sha(HERE / k)
        for k in (
            "fresh_eval.py",
            "fresh_data.py",
            "fresh_prep.py",
            "core29.py",
            "silent29.py",
            "small29.py",
            "frame29.py",
            "fast29.py",
            "kernel29.py",
            "gpu.sh",
        )
    } | E.source()


def sample(model, h, arm, name, g, slots, mode):
    cases = [(g, j, mode, 28439 if g == 2 else X.DRIFT) for j in slots]
    with X.use():
        x = E.measure(model, h, arm, cases, conditions(name), "dev", repeat=4)
    return {
        k: v
        for k, v in x.items()
        if k
        in (
            "screen",
            "table",
            "t",
            "surface",
            "eye",
            "reward",
            "likelihood",
            "pose",
            "field_full",
            "risk",
            "pose_errors",
        )
    }


def known():
    assert GPU
    TR.pin_kernels()
    out = {}
    for name in (WORLD, "study-joint", *CANDIDATE):
        check()
        model, h, arm, digest = open_case(name)
        x = sample(model, h, arm, name, 2, [0, 2], "poor")
        errors = {}
        for i, j in enumerate((0, 2)):
            with np.load(RUN / "evaluation-dev" / name / f"poor-2-{j}.npz") as old:
                assert json.loads(str(old["header"]))["checkpoint"] == digest
                for key in ("t", "eye", "surface", "reward", "pose", "risk", "likelihood", "field_full"):
                    if key not in old:
                        continue
                    assert np.array_equal(old[key], x[key][i]), (name, key)
                for m, kind in enumerate(x["table"]):
                    delta = float(
                        np.abs(old["screen"][list(old["table"]).index(kind)] - x["screen"][i, m]).max()
                    )
                    errors[str(j) + "_" + kind] = delta
        assert max(errors.values()) < 1.0e-5
        out[name] = errors
        print(name, errors, flush=True)
        del model, h
    save("fresh_device_check", dict(code=receipt(), replay=out))


def fixed(g, mode):
    ref = json.loads((HERE / "fresh_census.json").read_text())
    stamp = X.ROOT / f"physical-{g}.json"
    assert sha(stamp) == ref["reviews"][str(g)]
    proof = json.loads(stamp.read_text())
    assert sha(X.path(g, mode)) == proof["inputs"][mode]
    assert sha(X.ROOT / f"physical-{g}.npz") == proof["addresses"]
    for entry in proof["worlds"]:
        _, raw, cell, done = X.material(g, entry["j"])
        assert sha(raw) == entry["raw"] and sha(cell) == entry["grade"]
    return sha(stamp)


def test(name, modes):
    assert GPU
    TR.pin_kernels()
    identity = receipt()
    proof = json.loads((HERE / "fresh_device_check.json").read_text())
    assert proof["code"] == identity
    model, h, arm, digest = open_case(name)
    path = RUN / "independent" / name
    path.mkdir(exist_ok=True, parents=True)
    tic = time.monotonic()
    for mode in modes:
        assert mode in X.MODES[:3] or (name in (WORLD, *CANDIDATE) and mode in X.MODES[3:])
        for g in X.GROUPS:
            check()
            output = path / f"{g}-{mode}.npz"
            header = dict(agent=name, model=digest, source=identity, sensor=mode, group=g, draws=4)
            if output.exists():
                with np.load(output) as old:
                    assert json.loads(str(old["metadata"]))["base"] == header
                continue
            evidence = fixed(g, mode)
            z = []
            order = []
            for parity in (0, 1):
                for j in range(parity, 24, 4):
                    check()
                    slots = (j, j + 2)
                    rows = sample(model, h, arm, name, g, slots, mode)
                    assert list(rows.pop("table")) == conditions(name)
                    order.extend(slots)
                    z.append(rows)
            ix = np.argsort(order)
            assert np.array_equal(np.array(order)[ix], np.arange(24))
            values = {k: np.concatenate([r[k] for r in z])[ix] for k in z[0]}
            assert all(np.isfinite(data).all() for data in values.values())
            metadata = dict(base=header, inputs=evidence, variants=conditions(name))
            with output.with_suffix(".part").open("wb") as f:
                np.savez(f, metadata=json.dumps(metadata, sort_keys=True), **values)
            output.with_suffix(".part").replace(output)
            print(name, g, mode, "checked", round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        known()
    else:
        for name in sys.argv[1].split(","):
            test(name, sys.argv[2].split(","))
