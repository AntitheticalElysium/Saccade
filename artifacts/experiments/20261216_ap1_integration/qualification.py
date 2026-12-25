"""Inspect the final world's credit surface and independent policy qualification."""

from .common import HERE, OUT, dump, measure, np, read, torch
from .path_stats import load_parts
import sys


def release(partial):
    s = load_parts("grade", None if partial else 24)
    s["end"] = s["end"].astype(bool)
    s["death"] = s["death"].astype(bool)
    assert len(np.unique(s["ep"])) == len(s["ep"])
    assert np.array_equal(s["end"], s["death"][:, -1])
    assert not s["death"][:, :-1].any()
    e = s["ep"]

    def pair(x, y):
        out = {}

        def check(metric, vals, mask, guard):
            assert mask.dtype == np.bool_
            v = vals.mean(1)
            a = measure(e, v, mask)
            if a:
                use = mask.reshape(len(e), -1)
                index = use.any(1)
                n = int(index.sum())
                counts = use.sum(1)[index]
                sums = (use * v.reshape(len(e), -1)).sum(1)[index]
                ix = np.random.default_rng(1210).integers(0, n, (4000, n))
                lower = np.quantile(sums[ix].sum(1) / counts[ix].sum(1), 0.05)
                a.update(
                    lower=lower, margin=guard, would_clear=None if guard is None else bool(lower >= -guard)
                )
                a["tapes"] = [float(vals[:, j][mask].mean()) for j in range(vals.shape[1])]
            out[metric] = a

        def delta(k):
            return s[x + "_" + k] - s[y + "_" + k]

        check("visual", delta("visual"), ~s["end"], 0.0002)
        check("ending", delta("visual"), s["end"], None)
        check("reward", delta("reward"), ~s["death"] & (s["reward"] == 0), 0.01005)
        check("nonzero", delta("reward"), ~s["death"] & (s["reward"] != 0), 0.01005)
        check("continued", delta("cont"), ~s["death"], 0.01005)
        check("termination", delta("cont"), s["death"], 0.01005)
        check("joint", delta("cont") + delta("reward"), np.ones_like(s["death"]), None)
        check("joint_ordinary", delta("cont") + delta("reward"), (~s["end"])[:, None].repeat(32, 1), None)
        check("joint_ending", delta("cont") + delta("reward"), s["end"][:, None].repeat(32, 1), None)
        return out

    comparisons = {
        x + "_" + y: pair(x, y)
        for x, y in [("candidate", "uniform"), ("published", "uniform"), ("candidate", "published")]
    }
    for label, value in comparisons.items():
        print(
            label, [(k, round(v["mean"], 5), round(v["lower"], 5)) for k, v in value.items() if v is not None]
        )
    if not partial:
        dump("qualification", comparisons)


def visual(partial):
    x = load_parts("visual", None if partial else 40)
    ids = x["idx"]
    n = len(ids)
    d = np.load(OUT / "decision.npz")
    ep = d["ep"][ids]
    p = d["prob"][ids].astype(float)
    z = d["scores"][ids].astype(float)
    assert np.array_equal(ids, np.arange(256, 256 + n))
    assert len(np.unique(ep)) == n
    result = {}
    weights = [("v" + str(k + 1), p[:, k]) for k in range(10)]
    for k in [5, 9]:
        for j, role in enumerate(["outcome", "visual"]):
            w = torch.from_numpy(z[:, k, :, j] / 0.125).softmax(-1).numpy()
            weights.append((f"{role}_{k + 1}", w))
    for arm in ["without_store", "with_store"]:
        score = x[arm]
        current = {}
        for cohort, rows in [("ordinary", ids < 384), ("ending", ids >= 384)]:
            if not rows.any():
                continue
            visual = score[:, :, 1]
            base = visual.mean(1)
            incumbent = (p[:, 5] * visual).sum(1)
            entry = {}
            for key, pr in weights:
                gain = (pr * visual).sum(1)
                entry[key] = dict(
                    vs_uniform=measure(ep, gain, rows, base),
                    vs_served=measure(ep, gain, rows, incumbent),
                    vs_average_look=measure(ep, gain, rows, (pr[rows].mean(0) * visual).sum(1)),
                )
            entry["best_possible"] = measure(ep, visual.max(1), rows, base)
            entry["target_sd"] = np.sqrt(score[rows].var(1).mean(0))
            for j in (5, 9):
                labels = score[rows] - score[rows].mean(1, keepdims=True)
                pred = z[rows, j] - z[rows, j].mean(1, keepdims=True)
                scale = np.array(read(HERE / "trace.json")[0]["scale"])
                target = labels / scale
                entry["calibration_" + str(j + 1)] = dict(
                    normalized_target_rms=np.sqrt((target**2).mean((0, 1))),
                    prediction_rms=np.sqrt((pred**2).mean((0, 1))),
                    calibration_slope=(target * pred).sum((0, 1)) / (pred**2).sum((0, 1)),
                    normalized_improvement=1 - ((target - pred) ** 2).mean((0, 1)) / (target**2).mean((0, 1)),
                )
            current[cohort] = entry
        result[arm] = current
    for arm, group in result.items():
        q = group["ordinary"]
        print(
            arm,
            len(ids),
            [
                (k, np.round([q[k]["vs_uniform"]["difference"], *q[k]["vs_uniform"]["ci95"]], 6).tolist())
                for k in ("v6", "v10", "visual_6", "outcome_6")
            ],
        )
    if not partial:
        dump("local_visual", result)


if __name__ == "__main__":
    (visual if "visual" in sys.argv else release)("--partial" in sys.argv)
