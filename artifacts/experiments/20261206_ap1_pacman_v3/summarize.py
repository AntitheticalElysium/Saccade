"""steering.py's readings in tables: Codex's scorer on the sealed panel, the junction test by junction type, the held
panel. PYTHONPATH=. .venv/bin/python -m artifacts.experiments.20261206_ap1_pacman_v3.summarize [TAG]"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "ckpt_10"
SCORE = importlib.import_module("artifacts.experiments.20261205_pacman_v3_data.score")


def main():
    panel = json.loads((HERE.parent / "20261205_pacman_v3_data" / "run" / "sealed_dev_panel.json").read_text())
    d = json.loads((HERE / "run" / f"steering_{TAG}.json").read_text())
    out = {}
    for name, x in d.items():
        z = np.load(HERE / "run" / f"sealed_{name}_{TAG}.npz")
        sealed = SCORE.measure(panel, {a: z[a] for a in ("turn", "straight", "release", "late")})
        junc = {}
        for kind, sel in (("open", [r for r in x["junctions"] if r["open"]]), ("corner", [r for r in x["junctions"] if not r["open"]])):
            junc[kind] = {"n": len(sel), **{arm: {c: sum(r[arm][0] == c for r in sel) for c in ("turn", "straight", "stop", "other", "lost")}
                                            for arm in ("key", "none")},
                          "on_turned_branch_by_frame_2": {arm: sum(bool(r[arm][1]) for r in sel) for arm in ("key", "none")}}
        h = x["held"]
        held = {"n": len(h), "first_direction_correct": sum(bool(r["first_direction"]) for r in h),
                "within_8px": {f: sum(r["within_8px"][f - 1] for r in h) for f in (1, 2, 5, 10)}}
        out[name] = {"sealed": sealed, "junctions": junc, "held": held}
    (HERE / "run" / f"steering_{TAG}_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, o in out.items():
        s = o["sealed"]
        print(f"== {name} {TAG}")
        print("  sealed right-angle panel (96): both first directions correct", s["both_first_directions_correct"])
        for arm, r in s["arms"].items():
            print(f"    {arm:8s} first direction {r['first_direction_correct']:3d}  other way {r['first_alternate_direction']:3d}  stopped {r['first_stopped']:3d}"
                  f"  off-axis {r['first_off_axis']:3d}  speed x{r['first_relative_speed']:.2f}  within 8 px at 1/5/10/16: {list(r['within_8px'].values())}")
        for kind, j in o["junctions"].items():
            print(f"  junctions {kind} ({j['n']}): key {j['key']}  none {j['none']}  turned by frame 2: {j['on_turned_branch_by_frame_2']}")
        print(f"  held panel ({o['held']['n']}): first direction {o['held']['first_direction_correct']}, within 8 px at 1/2/5/10: {o['held']['within_8px']}")


if __name__ == "__main__":
    main()
