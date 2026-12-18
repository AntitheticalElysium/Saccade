"""Upper bound on spatial reach of earlier, unambiguous cross-life source transitions for a future belief read."""

import json
import numpy as np
from pathlib import Path
import data_dir as D
from layout import OFF

ROOT = Path(__file__).resolve().parent


def run():
    rows = []
    values = json.loads((ROOT / "laws.json").read_text())["batches"]
    for g in range(9, 13):
        z = dict(np.load(D.DATA / f"meta{g}.npz"))
        logged = dict(np.load(ROOT / "run" / f"logged{g}.npz"))
        t = logged["time"]
        for r in values[str(g)]["strict"]:
            j = r["world"] % 24
            i = t[j, r["source"]] + 1
            h = t[j, r["action_index"]]
            assert z["life"][j, i] < z["life"][j, h]
            # At prediction, measure overlap both with donor before and just after the outcome.
            prior = z["pos"][j, i - 1 : i + 1]
            current = z["pos"][j, h]
            shared = (
                np.min(
                    np.max(
                        np.abs(
                            current + OFF[:, None, None, :] - prior[None, :, None, :] - OFF[None, None, :, :]
                        ),
                        axis=-1,
                    )
                )
                == 0
            )
            anchor = bool(z["anchor"][j, h] and z["anchor"][j, i])
            kind = r["tag"]
            levels = {"drink": [1, 2, 3, 4], "plant": [1, 2, 4, 6, 8], "cow": [1, 2, 3, 4, 6, 8]}[kind]
            before = {"drink": "raw", "plant": "food", "cow": "food"}[kind]
            change = "d" if before == "raw" else "f"
            # Every prior event in an earlier life that alone resolves the yield. Include same sites as well.
            exact = (
                np.minimum(9 - logged[before][j, :, None], np.array(levels)[None])
                == logged[change][j, :, None]
            ).sum(1) == 1
            earlier = z["life"][j, t[j]] < z["life"][j, h]
            events = np.flatnonzero(logged[kind][j] & ~logged["dead"][j] & exact & earlier)
            assert r["source"] in events
            many = False
            for s in t[j, events]:
                if not z["anchor"][j, h] or not z["anchor"][j, s]:
                    continue
                xy = z["pos"][j, s : s + 2]
                if (
                    np.max(
                        np.abs(
                            current + OFF[:, None, None, :] - xy[None, :, None, :] - OFF[None, None, :, :]
                        ),
                        axis=-1,
                    )
                    == 0
                ).any():
                    many = True
                    break
            rows.append(
                dict(
                    tag=r["tag"],
                    w=r["world"],
                    anchor=anchor,
                    any_source=many,
                    reachable=bool(anchor and shared),
                    prior_age=h - i,
                    within256=bool(h - i <= 256),
                    same_location=bool((prior[0] == current).all()),
                )
            )
    res = {}
    for tag in ["all", "drink", "cow", "plant"]:
        samples = [r for r in rows if tag == "all" or r["tag"] == tag]
        res[tag] = dict(
            n=len(samples),
            worlds=len({r["w"] for r in samples}),
            **{
                k: sum(int(r[k]) for r in samples)
                for k in ["anchor", "any_source", "reachable", "within256", "same_location"]
            },
        )
    print(res)
    (ROOT / "reach.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    run()
