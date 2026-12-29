"""Paired, matched-history comparison of input and output reference frames."""

import scan_review as A
from score30_base import HERE, write, sha
import json

if __name__ == "__main__":
    q = json.loads((HERE / "axes_check.json").read_text())
    assert (
        q["gpu"]
        and q["original"]
        and q["sources"]["program"] == sha(HERE / "axes30.py")
    )
    for arm in q["settings"]["arms"]:
        record = json.loads((HERE / ("scan_train_" + arm + ".json")).read_text())
        assert record["axes_hash"] == q["sources"]
    names = [
        n + "_full" for n in ("reference", "dated", "compass", "calendar", "common")
    ]
    results = A.evaluate(names, A.SEEDS)
    write("axis_comparison", results)
    from late_score30 import metrics, case

    all_results = {}
    for mode in A.SCALES:
        original = case("dated", mode)
        tab = all_results[mode] = {}
        for how in ("compass", "calendar", "common"):
            changed = case(how, mode)
            tab[how] = {t: metrics(changed[t], original[t]) for t in original}
    write("axis_hidden", all_results)
