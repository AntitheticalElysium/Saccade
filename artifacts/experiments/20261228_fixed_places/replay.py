"""PLAN.md: Codex's joint world (../20261228_camera_world) replays its walks with the places of the last 128 steps corrected, or left as first written. Codex's code and world are only read; everything is written here.

    bash ../20261226_query_speed/run.sh gpu maze ../20261228_fixed_places/replay.py walk first|second plain|both corrected|fixed
    .venv/bin/python replay.py score                      # (from the repository's root, with the full path)"""
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
WORLD = HERE.parent / "20261228_camera_world"
sys.path[:0] = [str(WORLD), str(HERE.parent / "20261228_maze_clock")]


def walk(group, setting, places):
    import quiet
    quiet.start()
    import chronology, cross, instrument, one_view, support
    from expected import judge as J
    out = HERE / "run"
    out.mkdir(exist_ok=True)
    if not (out / "pilot.pt").exists():
        (out / "pilot.pt").symlink_to(WORLD / "run/pilot.pt")
    begin = chronology.Publication.__init__

    def fixed(self, *a, **k):
        begin(self, *a, **k)
        self.revise = False                                              # each moment stays where it was filed
    both = setting == "both"
    with (patch.object(J, "ROOT", out), patch.object(chronology.Publication, "__init__", fixed if places == "fixed" else begin),
          cross.extra() if group == "second" else nullcontext(), support.use() if both else nullcontext(), one_view.use() if both else nullcontext(),
          instrument.rename("pilot", f"-{group}-{setting}-{places}")):
        J.run("pilot", ["intact", "clean"])


def score():
    import cross
    from expected import judge as J
    theirs = {("first", "plain"): "pilot", ("first", "both"): "pilotprotectedslope", ("second", "both"): "pilotprotectedslope72"}
    for group in ("first", "second"):
        with cross.extra() if group == "second" else nullcontext():
            _, ix, maze, t, s, slot, target = J.eligible()
            order = np.lexsort((slot, s, ix))
            latest = np.full(len(t), -1)
            latest[ix[order]] = order
            use = latest >= 0
            known, truth = np.bincount(maze[use], minlength=J.N), J.records()["pose"].numpy()
            real, collect = J.rebase(truth, truth[:, :1]), lambda v: np.bincount(maze, v * use, minlength=J.N)

            def read(path):
                with np.load(path) as f:
                    hits = J.addresses.project(f["sources"], f["prior"][maze[ix], t[ix]], target[ix])
                    some = np.bincount(ix, hits, minlength=len(t)) > 0
                    off = np.linalg.norm(f["post"][:, :, :2] - real[:, :, :2], axis=-1)
                    return dict(new=collect(hits[latest]), any=collect(some), off=off[:, 200:].mean(1), g1=f["g1"][:, 1:].mean(1), cell=collect(f["weighted"]))
            for setting in ("plain", "both"):
                for movement in ("intact", "clean"):
                    paths = {k: HERE / f"run/pilot-{group}-{setting}-{k}-{movement}.npz" for k in ("corrected", "fixed")}
                    if not all(p.exists() for p in paths.values()):
                        continue
                    a, b = (read(p) for p in paths.values())
                    show = lambda v, k=100.: "{:.2f} [{:+.2f}, {:+.2f}]".format(*(k * x for x in v))
                    ratio = lambda x, y: np.array(J.bootratio(x, y)) - 1
                    print(f"\n{J.N} walks, {setting}, {'poor' if movement == 'intact' else 'exact'} movement, {int(use.sum())} returning surfaces")
                    print(f"  newest in the right cell: corrected {100 * a['new'].sum() / known.sum():.2f}%, fixed {100 * b['new'].sum() / known.sum():.2f}%; corrected minus fixed {show(J.ratios(a['new'] - b['new'], known))} points")
                    print(f"  any in the right cell:    corrected {100 * a['any'].sum() / known.sum():.2f}%, fixed {100 * b['any'].sum() / known.sum():.2f}%; corrected minus fixed {show(J.ratios(a['any'] - b['any'], known))} points")
                    print(f"  off: corrected {a['off'].mean():.3f} m, fixed {b['off'].mean():.3f}; difference {show(J.ci(a['off'] - b['off']), 100)} cm")
                    print(f"  the world's error, corrected over fixed: where it returns {show(ratio(a['cell'], b['cell']))}%, everywhere {show(ratio(a['g1'], b['g1']))}%")
                    if (group, setting) in theirs:
                        with np.load(paths["corrected"]) as x, np.load(WORLD / "run" / f"{theirs[group, setting]}-{movement}.npz") as y:
                            print("  against Codex's own replay, the largest difference in anything saved:", max(float(np.nanmax(np.abs(x[k] - y[k]))) for k in y.files))


if __name__ == "__main__":
    walk(*sys.argv[2:]) if sys.argv[1] == "walk" else score()
