"""Check both directions of the branched update on known histories and against the saved official file."""

from base30 import GPU, OLD, D, RUN, sha, save, np
import oldpair30 as V
import physical29 as J
import json


def verify():
    assert not GPU
    stats = []
    gap = []
    cursors = []
    for batch in range(0, 96, 2):
        if batch >= 16 and sum(cursors) > 110:
            break
        with np.load(
            D.RUN / "revisions" / "study-joint" / "dev_poor" / f"{batch}.npz"
        ) as f:
            for i, (g, j) in enumerate(f["rows"]):
                selected = f["selected"][i].astype(int)
                path = f["pose"][i].astype(float)
                h = f["field"][i].astype(float)
                w = f["weight"].astype(float)
                code = f["clock"].astype(float)
                key = code[selected] - code[:, None]
                z = f["proposal"][i].astype(float)
                gain = f["strength"][i].astype(float)
                # Two controls must respectively be identical to native and hold the beginning.
                packs = lambda v: np.stack([v, 0 * v, v, v, v])
                x, err = V.spatial(
                    g, j, selected, path, packs(h), w, packs(z), packs(gain), key
                )
                native = J.relation(g, j, dict(pose=path, field_full=h), selected)
                for label in ("objects", "rays"):
                    stem = "full_" if label == "objects" else "full_ray_"
                    for kind in ("all", "distinct", "isolated"):
                        for own, ref in (("end", "later"), ("held", "gone")):
                            raw = native[kind][stem + ref]
                            stored = x[kind + "_" + label + "_" + own]
                            gap.append(abs(raw - stored).max())
                    prefix = "distinct_" + label + "_"
                    gap.extend(
                        [
                            abs(x[prefix + "deny"] - x[prefix + "held"]).max(),
                            abs(x[prefix + "other"] - x[prefix + "end"]).max(),
                        ]
                    )
                cursors.append(x["distinct_objects_end"][0])
                stats.append(err)
    assert len(stats) >= 16 and max(gap) < 1.0e-4 and max(stats) < 1.0e-4
    report = dict(
        code=sha(V.__file__),
        check=sha(__file__),
        maximum=max(stats),
        score_gap=max(gap),
        walks=len(stats),
        pairs=int(sum(cursors)),
    )
    print(report, flush=True)
    save("pair_world_check", report)


if __name__ == "__main__":
    verify()
