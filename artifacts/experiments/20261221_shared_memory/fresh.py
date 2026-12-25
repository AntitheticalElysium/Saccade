"""Independent paired worlds. Keep source policy, rendering, sensor and respawn untouched."""

import inspect, json, numpy as np, types, os
from importlib import import_module
from pathlib import Path

R = Path(__file__).resolve().parent
P = R.parent
STEPS = 2000


def workspace():
    return Path((R / "run" / "fresh_path").read_text().strip())


def variants(grid):
    rng = np.random.default_rng(24381)
    standard = {"thirst_period": 20, "hunger_period": 25, "fatigue_period": 30, "recover_period": 25}
    damage = rng.permutation(np.repeat([1, 3, 4, 5], 6))
    clocks = [
        {k: int(rng.choice([x for x in grid[k] if x != v])) for k, v in standard.items()} for _ in range(24)
    ]
    return [
        [
            dict(**(clocks[j] if k & 1 else {}), **({"zombie_damage": int(damage[j])} if k & 2 else {}))
            for j in range(24)
        ]
        for k in range(4)
    ]


def modify(code, left, right):
    assert code.count(left) == 1, left
    return code.replace(left, right)


def main():
    import tempfile

    path = R / "run" / "fresh_path"
    if not path.exists():
        path.write_text(tempfile.mkdtemp(dir="/tmp", prefix="saccade-chronology-"))
    c = import_module("artifacts.experiments.20261218_phase2.collect")
    rules = variants(c.old.R.GRID)
    code = inspect.getsource(c.main)
    code = modify(code, "range(9)", "range(4)")
    code = modify(code, "21826010 + g", "82161221")
    code = modify(code, "seen.update(hashes)", "pass")
    code = modify(code, 'seen.update(json.loads(path.read_text())["hashes"])', "pass")
    code = modify(code, "(np.arange(N) + g) % 2", "np.full(N,g!=0,dtype=int)")
    code = (
        code[: code.index("        gen = np.random.default_rng")]
        + "        rules = planned[g]\n"
        + code[code.index("        params = L.stack(rules)") :]
    )
    env = dict(c.__dict__, RUN=workspace(), planned=rules, T=STEPS)
    exec(compile(code, "<new real world trials>", "exec"), env)
    env["main"](False)
    records = [json.load(open(workspace() / f"batch{i}.json")) for i in range(4)]
    maps = set(records[0]["hashes"])
    assert len(maps) == 24 and all(q["hashes"] == records[0]["hashes"] for q in records)
    for name in ("20261218_request_context", "20261220_law_demand"):
        for q in (Path.home() / ".cache/saccade_runs" / name / "data").glob("batch*.json"):
            assert not maps.intersection(json.load(open(q))["hashes"])
    (R / "fresh_manifest.json").write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
