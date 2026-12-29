"""Reserve the same strict swaps on additional walks before collecting any predictions."""

from pathlib import Path
import inspect, json, sys, time, hashlib
import numpy as np
import survey, panel

ROOT = Path(__file__).resolve().parent
DATA = survey.OUT / "new_pairs"
DATA.mkdir(exist_ok=True)
GROUPS = tuple(range(130, 142))
FILE = ROOT / "hint_cases.json"


def panel_cases():
    # Use the exact previous selection with just the exposure groups changed.
    text = inspect.getsource(panel.panels)
    needle = "for g in (2, 3, 4, 5):"
    assert text.count(needle) == 1
    ctx = {**vars(panel), "GROUPS": GROUPS}
    exec(compile(text.replace(needle, "for g in GROUPS:"), "<pair criteria>", "exec"), ctx)
    return ctx["panels"]()


def make():
    manifest = json.loads((ROOT.parents[2] / "artifacts" / "maze_v2" / "manifest.json").read_text())
    for g in GROUPS:
        assert manifest["shards"][g]["split"] == ("turns" if g in (130, 131) else "probe")
        path = survey.OUT / f"survey{g}.npz"
        if not path.exists():
            with np.load(survey.RAW / f"raw-{g:05d}.npz") as z:
                walks = [survey.targets(z, j)[0] for j in range(24)]
            with path.with_suffix(".part").open("wb") as f:
                np.savez(f, **{k: np.stack([x[k] for x in walks]) for k in walks[0]})
            path.with_suffix(".part").replace(path)
    cases, total = panel_cases()
    strict = {}
    for label, c in cases.items():
        if not any(c["never"]):
            continue
        take = np.flatnonzero(c["never"])
        d = {**c, **{k: [c[k][v] for v in take] for k in ("never", "indices", "inactive")}}
        d["tmax"] = int(survey.PICK[d["indices"][-1]])
        assert all(d["never"]) and all(d["inactive"])
        strict[label] = d
    assert sum(len(x["never"]) for x in strict.values()) == int(total["never_referenced"])
    FILE.write_text(json.dumps(dict(cases=strict, candidates=total), indent=1) + "\n")
    print("census", total, len(strict), sum(v["tmax"] + 1 for v in strict.values()), flush=True)


def render():
    import recolour as C

    C.BASE = DATA / "material"
    C.BASE.mkdir(exist_ok=True)
    records = json.loads(FILE.read_text())["cases"]
    t = time.monotonic()
    for key, c in records.items():
        f = C.BASE / f"{key}.npz"
        if f.exists():
            continue
        result = C.one(c)
        assert result["worst_factual"] == 0 and result["pose_delta"] == 0
        print(
            key,
            int(sum(result["qualified"])),
            len(result["qualified"]),
            round(time.monotonic() - t, 1),
            flush=True,
        )


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        {"make": make, "render": render}[mode]()
