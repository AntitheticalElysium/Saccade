"""Arithmetic checks on stored summaries. Optional support check uses the local precomputed observation rows."""

from pathlib import Path
from collections import Counter
import numpy as np
import json
import sys

ROOT = Path(__file__).parent


def read(k):
    return json.loads((ROOT / (k + ".json")).read_text())


def check():
    p = read("packet")
    assert p["inputs"] == [81 * 27, 21 * 21 * 3, 6 * 4] and sum(p["inputs"]) == p["packet_bytes"]
    assert p["grad_difference_all_batches"] == p["max_difference"] == 0
    fb = read("feedback")
    f = np.load(ROOT / "feedback.npz")
    assert len(set(f["id"])) == 436 and len(set(f["e"])) == 373
    for j, arm in enumerate(("empty", "repeat", "empty_first_only", "new_noise")):
        for metric in ["dv", "dw"]:
            v = f[metric][:, j]
            arr = fb[arm][metric]
            np.testing.assert_allclose(np.quantile(v, 0.5, axis=0), arr["median"], rtol=1e-5)
            np.testing.assert_allclose(np.quantile(v, 0.9, axis=0), arr["q90"], rtol=1e-5)
            assert (v > 0).sum(0).tolist() == arr["changed"]
    assert not f["dv"][:, 1].any()
    np.testing.assert_equal(f["dv"][:, 0, 1], f["dv"][:, 2, 1])
    h = read("sensed")
    for category in ("reference", "changed_source", "confirmation_source", "changed_test"):
        for label in ("day", "night", "dark", "all"):
            a, b, c = [np.array(h[category][label + "_" + k][:2]) for k in ("all", "near", "else")]
            np.testing.assert_equal(a, b + c)
    donor = np.load(ROOT.parent / "20261217_phase1_evidence/donors.npz")
    mask = donor["stable"] == 0
    n = np.bincount(donor["site"][mask].astype(int), weights=donor["writes"][mask], minlength=566)
    print(
        "Target rows, eligible poses per target summed, source writes, median, max, unsupported:",
        len(n),
        int(mask.sum()),
        int(n.sum()),
        np.median(n),
        n.max(),
        int((n == 0).sum()),
    )
    assert n.sum() == 48344 and (n == 0).sum() == 4
    for mode in ("dev", "origin", "yield"):
        d = read(mode)
        for tau in ["0.2", "0.5"]:
            a = d[tau]["matched"]
            for qual in ["all", "bright_target", "no_brighter", "single", "single_bright_target"]:
                sizes = [
                    a[name + "_" + qual] for name in ("prior", "command", "command_aim_slot", "slot_world")
                ]
                assert sorted(sizes, reverse=True) == sizes
        if "--full" not in sys.argv:
            continue
        # Recount the deep-dark vs bright sets using four independent dictionaries.
        tables = {
            k: [Counter() for _ in range(4)] for k in ("prior", "command", "command_aim_slot", "slot_world")
        }
        for path in sorted((ROOT / "run").glob(mode + "*.npy")):
            x = np.load(path, mmap_mode="r")
            # col order in support.NAMES. Keep bright returns only.
            filt = (x[:, 12] >= 0) & (x[:, 13] >= 0.5) & ((x[:, 11] < 0.2) | (x[:, 11] >= 0.5))
            for world, _, slot, _, _, _, old, action, aimed, changed, _, lum, *rest in x[filt]:
                idx = int(2 * changed + (lum < 0.2))
                for key, signature in zip(
                    tables,
                    [(old,), (old, action), (old, action, aimed, slot), (old, action, aimed, slot, world)],
                ):
                    tables[key][idx][signature] += 1
        for key, (s, t, u, v) in tables.items():
            assert sum((s & t & u & v).values()) == d["0.2"]["matched"][key + "_bright_target"]
        print("verified matched bright-target counts", mode)
    print("Checks passed")


if __name__ == "__main__":
    check()
