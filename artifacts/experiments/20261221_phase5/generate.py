"""Recreate the balanced worlds on disk. Keep original files and directories read only."""

import sys, json, inspect
from pathlib import Path
import numpy as np
from importlib import import_module

R = Path(__file__).resolve().parent
D = R / "run" / "data"
D.mkdir(exist_ok=True, parents=True)
src = R.parent / "20261221_shared_memory"
sys.path.insert(0, str(src))
import balance as B


def main():
    c = import_module("artifacts.experiments.20261218_phase2.collect")
    source = json.loads((src / "balanced_manifest.json").read_text())
    old, rules, changes, _ = B.timetable(c.old.R.GRID)
    assert json.loads(json.dumps(rules)) == source["train"]
    glb = {"np": np}
    exec(inspect.getsource(B.variants).replace("24381", "832205"), glb)
    additional = glb["variants"](c.old.R.GRID)

    def emit(groups, steps, seed, table):
        s = inspect.getsource(c.main)
        for a, b in [
            ("range(9)", "groups"),
            ("21826010 + g", seed),
            ("seen.update(hashes)", "pass"),
            ('seen.update(json.loads(path.read_text())["hashes"])', "pass"),
            ("(np.arange(N) + g) % 2", "np.asarray([bool(x) for x in table[g]],int)"),
        ]:
            s = B.modify(s, a, b)
        s = (
            s[: s.index("        gen = np.random.default_rng")]
            + "        rules=table[g]\n"
            + s[s.index("        params = L.stack(rules)") :]
        )
        env = dict(c.__dict__, RUN=D, table=table, groups=groups, T=steps)
        exec(compile(s, "<same collected sensors>", "exec"), env)
        env["main"](False)

    emit(sorted(old), 5000, "21826010 + g", rules)
    for g in old:
        assert json.loads((D / f"batch{g}.json").read_text())["hashes"] == old[g]["hashes"]
        with np.load(D / f"meta{g}.npz") as m, np.load(B.source / f"meta{g}.npz") as orig:
            for i in set(range(24)) - set(source["lanes"][str(g)]):
                for f in ("act", "done", "reward", "first", "length"):
                    assert np.array_equal(m[f][i], orig[f][i])
    emit(range(4), 2000, "65180122", additional)
    before = set()
    for name in ("20261218_request_context", "20261220_law_demand"):
        for p in (B.source.parent.parent / name / "data").glob("batch*.json"):
            before.update(json.loads(p.read_text())["hashes"])
    for panel in [source["test"], json.loads((src / "fresh_manifest.json").read_text())]:
        before.update(panel[0]["hashes"])
    info = {g: json.loads((D / f"batch{g}.json").read_text()) for g in [*old, *range(4)]}
    assert len(set(info[0]["hashes"])) == 24 and not set(info[0]["hashes"]) & before
    assert all(info[i]["hashes"] == info[0]["hashes"] for i in range(4))
    (R / "manifest.json").write_text(json.dumps(info, indent=1) + "\n")
    print("verified", len(changes), flush=True)


if __name__ == "__main__":
    main()
