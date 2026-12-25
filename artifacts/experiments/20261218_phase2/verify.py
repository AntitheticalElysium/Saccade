"""Independent arithmetic and repeatability checks on archived predictions. Run after analyze.py."""

import numpy as np
from analyze import ROOT, group, bundle
import json


def verify():
    z = bundle()
    scores = json.loads((ROOT / "statistics.json").read_text())
    cases = dict(np.load(ROOT / "cases.npz"))
    split = json.loads((ROOT / "acquisition.json").read_text())
    assert len(set(h for a in split["batches"] for h in a["hashes"])) == 216
    p = group(z, "p")
    d = group(z, "b")
    c = p["tag"] == "change"
    m = d["tag"] == "matched"
    w = cases["change"]
    r = cases["matched"]
    assert np.array_equal(
        w[:, :7], np.stack([p[k][c] for k in ["world", "t", "c", "commanded", "old", "cls", "boundary"]], 1)
    )
    assert np.array_equal(w[:, 8], p["source_n"][c])
    assert np.array_equal(r[:, [0, 3, 4, 5]], np.stack([d[k][m] for k in ["world", "t", "c", "end_n"]], 1))
    assert len(w) == 573 and len(r) == 568
    assert set(p["world"]) == set(range(120, 216))
    assert np.all(r[:, 6:8] == 1)
    assert (p["delay"][c] > 8).all() and (d["delay"][m] > 8).all()
    assert np.array_equal(d["commanded"][m][::2], d["commanded"][m][1::2])
    all_checks = {}
    for packet, mask, section in [(p, c, "change"), (p, p["tag"] == "stable", "stable"), (d, m, "bind")]:
        for j, name in enumerate(packet["arms"]):
            val = packet["hard"][mask, j]
            hit = val == packet["cls"][mask, None]
            where = scores[section].get(name.rstrip("01"))
            if section == "bind":
                eq = val[::2] == val[1::2]
                if name in ["empty", "latest", "off0", "off1"]:
                    all_checks["different_" + name] = int((~eq).sum())
                    assert eq.all()
                hit = hit[::2] & hit[1::2]
            if where:
                expected = where["seeds"][int(name[-1]) if name[-1].isdigit() else 0]
                assert np.isclose(hit.mean(), expected)
        assert packet["hard"].shape[2] == 4
    for name in ["hits_all", "hits_unseen", "hits_stable", "hits_archived", "hits_changed"]:
        assert (p[name] <= p[name.replace("hits", "den")][:, None, None]).all()
    terrain = {}
    changes = {}
    for lab, u in [
        ("stone_path", (w[:, 4] == 4) & (w[:, 5] == 7)),
        ("tree_grass", (w[:, 4] == 5) & (w[:, 5] == 2)),
        ("other", ~(((w[:, 4] == 4) & (w[:, 5] == 7)) | ((w[:, 4] == 5) & (w[:, 5] == 2)))),
        ("old_view", w[:, -1] > 0),
        ("only_one_update", w[:, 9] == 1),
    ]:
        vals = p["correct"][c][u].mean((0, 2))
        terrain[lab] = dict(
            n=int(u.sum()),
            **{
                a: float(vals[[q for q, k in enumerate(p["arms"]) if k.rstrip("01") == a]].mean())
                for a in ["empty", "refine", "ridge", "latest", "pre", "post"]
            },
        )
    for seed in [1812, 1813]:
        record = json.loads((ROOT / f"train_{seed}.json").read_text())
        assert record["updates"] == 1152 and len(record["log"]) == 192
        assert record["log"][-1]["step"] == 1152
        assert all(set(k["world"] for k in record["log"] if k["epoch"] == j) == set(range(96)) for j in [0, 1])
        early, late = np.array([v["mean"] for v in record["log"]]).reshape(2, 96, 3, 2)
        changes[str(seed)] = {
            "seconds": record["log"][-1]["seconds"],
            "epoch1": early.mean(0).tolist(),
            "epoch2": late.mean(0).tolist(),
        }
    result = dict(audit=all_checks, transitions=terrain, learn=changes)
    (ROOT / "verification.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result)


if __name__ == "__main__":
    verify()
