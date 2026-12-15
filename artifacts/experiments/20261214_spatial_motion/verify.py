"""Independent row-by-row recount. Check finished paths, panel disjointness, training exposure and provenance."""

from collections import defaultdict
import hashlib, json
import numpy as np
from .stats import ROOT, ARMS, SEEDS, PANELS, DELTA, dump


def digest(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    load = lambda key: json.loads((ROOT / (key + ".json")).read_text())
    target = load("results")
    keys = defaultdict(set)
    paths = defaultdict(lambda: defaultdict(list))
    info = {}
    rows = 0
    for seed in SEEDS:
        source = []
        for arm in ARMS[:2]:
            sub = f"{seed}_{arm}"
            rec = load(sub + "/done")
            assert rec["updates"] == 280 and rec["frames"] == 360448 and not rec["resumed"]
            assert len(rec["delta_norms"]) == 5 and min(rec["delta_norms"].values()) > 0
            source.append(rec["initial_sha"])
            info[sub] = {}
            for name in ("world_128.pt", "world_280.pt", "prior_280.pt", "predictive_gaze.bin"):
                info[sub][name] = digest(ROOT / sub / name)
            assert load(sub + "/monitor")["monitor"]["windows"] == 2000
        assert source[0] == source[1]
        for panel in PANELS:
            raw = dict(np.load(ROOT / f"dream_{seed}_{panel}.npz"))
            for i, h in enumerate(raw["h"]):
                rows += 1
                ep = str(raw["episode"][i])
                keys[panel].add(ep)
                policy, lead = raw["policy"][i], raw["driver"][i]
                key = (seed, panel, ep, lead, policy)
                assert h not in paths[key]
                paths[key][h] = (raw, i)
    assert len(set.union(*keys.values())) == sum(map(len, keys.values())) == 64
    assert len(paths) == 576
    assert all(set(path) == set(range(1, 33)) for path in paths.values())
    counts = {}
    for H in (15, 32):
        agree = defaultdict(list)
        for (seed, panel, ep, lead, policy), path in paths.items():
            seq = [path[h] for h in range(1, H + 1)]
            fields = lambda k: [r[k][i] for r, i in seq]
            if not all(fields("valid")):
                continue
            for arm in ARMS:
                ok = True
                for k in ["tok", "cls"]:
                    total = sum(DELTA[v] for v in fields(arm + "_" + k))
                    ok &= np.array_equal(total, sum(fields("step")))
                agree[policy, arm].append(ok)
                if lead == arm and policy == "sample":
                    agree["own", arm].append(ok)
        for policy in ("sample", "record", "own", "engine"):
            metric = target[str(H)][policy]["both_end"]
            hits = []
            for j, name in enumerate(ARMS):
                v = agree[policy, name]
                assert len(v) == metric["counts"][j]
                assert abs(np.mean(v) - metric["means"][j]) < 1e-12
                hits.append(int(sum(v)))
            counts[f"{H}_{policy}"] = dict(hits=hits, paths=len(v))
    assert rows == 18432
    summary = dict(
        rows=rows, trajectories=len(paths), episodes=64, hits_in_order=ARMS, endpoints=counts, sha256=info
    )
    dump(ROOT / "verified.json", summary)
    print(rows, counts)


if __name__ == "__main__":
    main()
