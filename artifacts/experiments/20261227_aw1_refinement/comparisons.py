"""Descriptive simultaneous intervals over all 28 policy pairs, across maps or starts.
Added after seeing the first fit's imitation results. Keeps the original two primary
comparisons and their intervals in decisions.py. Cannot capture training-seed risk.
"""

from pathlib import Path
from itertools import combinations
import json, sys
import numpy as np
import decisions
from paired import bootstrap
import play_breakdown

H = Path(__file__).resolve().parent
names = decisions.EXPANDED


def contrast(table, ids):
    # Bootstrap the same groups together for all 28 contrasts, including the
    # identical maps across training fits. Reference repeats within a map
    # do not count as independent. Intervals use a fixed bootstrap scale.
    groups, code = np.unique(ids, return_inverse=True)
    assert table.shape == (len(code), len(names))
    counts = np.bincount(code)
    sums = np.stack([np.bincount(code, row) for row in table.T], axis=1)
    w = bootstrap(len(groups))
    means = (w @ sums) / (w @ counts)[:, None]
    duos = list(combinations(range(len(names)), 2))
    deltas = np.stack([means[:, j] - means[:, i] for i, j in duos], axis=1)
    err = deltas[1:] - deltas[:1]
    scale = deltas[1:].std(0, ddof=1)
    high = np.quantile((np.abs(err) / scale.clip(1.0e-12)).max(1), 0.95)
    result = dict(n=len(ids), groups=len(groups), critical=high, effects={})
    for idx, (i, j) in enumerate(duos):
        gap = deltas[0, idx]
        d = high * scale[idx]
        result["effects"][names[j] + "_minus_" + names[i]] = [gap, gap - d, gap + d]
    return result


def run(tags, panel, n):
    all_values = {}
    ids = None
    seen = set()
    for tag in tags:
        if panel == "decide":
            data, _ = decisions.gather(H / "run" / tag / f"panel_{n}_8", n)
            use = data["keep"]
            values = decisions.stats(data)
            root = data["world"][use]
            fields = {k: values[k][use] for k in ("nll", "accuracy", "teacher_kl")}
            seen.add(str(data["action"][use].tobytes()))
        else:
            assert panel == "play" and n % 16 == 0
            root = np.arange(n)
            memory = [play_breakdown.load(tag, k + "_predictive", n // 16)[0] for k in names]
            fields = {k: np.stack([v[k] for v in memory], axis=1) for k in ("reward", "survival")}
        if ids is None:
            ids = root
        np.testing.assert_array_equal(ids, root)
        for k, v in fields.items():
            all_values.setdefault(k, []).append(v)
    assert len(seen) <= 1
    output = dict(names=names, trained=tags, suite=panel, stats={})
    for key, values in all_values.items():
        avg = np.mean(values, 0)
        result = contrast(avg, ids)
        out = result["effects"]
        for k in (
            "carry_minus_packed",
            "carry_direct_minus_packed",
            "carry_direct_minus_carry",
            "split_minus_packed",
            "early_minus_split",
        ):
            print(key, k, np.round(out[k], 5))
        output["stats"][key] = result
    name = tags[0] if len(tags) == 1 else "pooled"
    (H / f"{name}_{panel}_allpairs_{n}.json").write_text(
        json.dumps(output, indent=1, allow_nan=False, default=lambda t: t.tolist()) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1].split(","), sys.argv[2], int(sys.argv[3]))
