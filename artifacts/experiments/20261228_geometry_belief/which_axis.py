"""Post hoc separation of the camera-center and orientation errors in the direct reader.
Restore only one original field at the final lookup. No change to the primary forecasts.
"""

from active import W, X, E, ROOT, RAY, answers, bases, screen
import json, sys
from collections import defaultdict
import numpy as np


def evaluate(name):
    panel = E.DEV if name == "dev" else (140, 141, 130, 131)
    queries = W.old_queries() if name == "dev" else X.panel(panel)[0]
    reference = json.loads((ROOT / f"active_{name}.json").read_text())
    books, reach = bases()
    result = {}
    for grade in ("poor", "clean"):
        by = defaultdict(list)
        for g in panel:
            raw = E.sensor(g)
            pose = W.perceived(raw["pose"], g, grade)
            rows = queries[queries[:, 0] == g, 1:]
            j, s, k, t, c = rows.T
            base = pose[j, s]
            current = pose[j, t]
            by["maze"].append(g * 24 + j)
            for m, d in books.items():
                guess, _ = answers(d[:, :256], pose, rows, reach, False)
                for lens in ("estimated", "correct"):
                    test = lambda x: screen(x, current, c, k, raw[lens][j, s, k])
                    hits = dict(
                        both=test(base),
                        neither=test(guess),
                        heading=test(np.c_[guess[:, :2], base[:, 2]]),
                        camera=test(np.c_[base[:, :2], guess[:, 2]]),
                    )
                    for field, win in hits.items():
                        by[f"{m}_{lens}_{field}"].append(win)
        both = {k: np.concatenate(a) for k, a in by.items()}
        rate = lambda v: E.interval(v, both["maze"])
        for m in books:
            for lens in ("estimated", "correct"):
                value = lambda field: both[f"{m}_{lens}_{field}"]
                out = result[f"{grade}_{m}_{lens}"] = {
                    k: rate(value(k)) for k in ("neither", "both", "heading", "camera")
                }
                out.update(
                    delta_angle=rate(value("heading") - value("neither")),
                    delta_position=rate(value("camera") - value("neither")),
                )
                old = reference[grade]["fits"]
                assert abs(old["external"][lens]["base"][0] - out["both"][0]) < 0.00001
                assert abs(old[f"{m}256"][lens]["base"][0] - out["neither"][0]) < 0.0001
                print(
                    name,
                    grade,
                    m,
                    lens,
                    *[round(out[k][0], 5) for k in ("neither", "heading", "camera", "both")],
                    flush=True,
                )
    (ROOT / f"which_axis_{name}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        assert name in ("dev", "extra")
        evaluate(name)
