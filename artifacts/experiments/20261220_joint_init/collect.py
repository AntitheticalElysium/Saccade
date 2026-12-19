"""New map disjoint experience; the frozen replay generator keeps the two policies' physical actions identical."""

from pathlib import Path
import sys, json
from importlib import import_module

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
RUN = ROOT / "run"


def main():
    m = import_module("artifacts.experiments.20261218_phase2.collect")
    groups = range(21, 28)
    m.T = 520
    m.RUN = RUN
    m.range = lambda *args: groups if args == (9,) else range(*args)
    m.main(False)
    archive = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
    allkeys = []
    data = []
    for i in range(28):
        parent = (
            archive
            if i < 13
            else P / "20261219_phase4/run"
            if i < 17
            else P / "20261219_phase4_sword/run"
            if i < 21
            else RUN
        )
        z = json.loads((parent / f"batch{i}.json").read_text())
        allkeys += z["hashes"]
        if i >= 21:
            data.append({k: z[k] for k in ["g", "steps", "ends", "offsets", "hashes"]})
    assert len(allkeys) == len(set(allkeys)) == 672
    (ROOT / "acquisition.json").write_text(json.dumps(data, indent=1) + "\n")
    print("all 672 distinct")


if __name__ == "__main__":
    main()
