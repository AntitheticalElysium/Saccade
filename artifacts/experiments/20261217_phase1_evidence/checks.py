"""Effect robustness. No model fits, new trajectories, selection by accuracy or statistical adaptation."""

from .common import np, info, report, npz, K
from .effects import Cluster
from .diagnose import cuts


def summarize(d):
    e = d["episode"]
    m = Cluster(e, np.ones(len(e), bool), 10000)
    out = {}
    arms = ["F", "A", "B", "AB", "table", "table_AB", "clear", "latest", "latest_pose", "stale"]
    if "whole_empty_hit" in d:
        arms += ["whole_empty", "neutral", "no_recent", "zero_record", "remove_record_and_recent"]
    cell = {}
    byarm = {}
    for k in arms:
        hit = d[k + "_hit"].mean(1)
        old = d[k + "_old"].mean(1)
        counts = np.bincount(e)
        ave = np.bincount(e, weights=hit)
        diff = hit - d["F_hit"].mean(1)
        change = np.bincount(e, weights=diff)
        keep = counts > 0
        leave = (diff.sum() - change[keep]) / (len(e) - counts[keep])
        byarm[k] = dict(
            hit=hit.mean(),
            old=old.mean(),
            other=1 - hit.mean() - old.mean(),
            unequal_game=m.calc(hit, d["F_hit"].mean(1)),
            average_game=ave[keep] / counts[keep],
            leave_range=[leave.min(), leave.max()],
            games_better=int((change > 0).sum()),
            games_worse=int((change < 0).sum()),
            new_per_cell=hit,
        )
        w = byarm[k]
        w["average_game"] = w["average_game"].mean()
        del w["new_per_cell"]
        w["split_half"] = [
            (d[k + "_hit"][:, j : j + K // 2].astype(float) - d["F_hit"][:, j : j + K // 2]).mean()
            for j in [0, K // 2]
        ]
        w["seed_gains"] = (d[k + "_hit"].astype(float) - d["F_hit"]).mean(0)
        cell[k] = d[k + "_hit"].astype(float).mean(1)
    out["arm"] = byarm
    y = cell["AB"] - cell["F"]
    early = d["F_old"].mean(1) - d["AB_old"].mean(1)
    out["old_drop"] = m.calc(early)
    out["other_drop"] = m.calc(y - early)
    out["other_cells_total"] = int(d["other"].sum())
    out["old_share_of_net"] = float(early.sum() / y.sum()) if y.sum() != 0 else None
    out["mean_per_game_gain"] = np.mean(np.bincount(e, weights=y)[keep] / counts[keep])
    areas = {}
    # Use the exposure before inspecting which errors changed.
    for tag, mask in dict(
        A_heavier=d["A_mass"] > d["B_mass"],
        B_heavier=d["B_mass"] > d["A_mass"],
        low_A=d["A_mass"] < 0.05,
        low_B=d["B_mass"] < 0.05,
        substantial_A=d["A_mass"] >= 0.25,
        substantial_B=d["B_mass"] >= 0.25,
        sensor_clear=(d["probe_actual"] == d["truth"]) & (d["probe_last_sensor"] == d["truth"]),
        other_than_stone=d["old"] != 4,
        visible_both=(d["n_unclassified"] == 0) & (d["covered"] > 0),
        high_interference=d["other_abs"] > 1,
    ).items():
        if mask.sum():
            sub = Cluster(e, mask)
            areas[tag] = {
                k: sub.calc(cell[k], cell["F"])
                for k in ["A", "B", "AB", "clear", "table", "table_AB", "latest"]
            }
    out["sensitivity"] = areas
    return out


def run():
    for label, src in [("changed", "raw"), ("stable", "raw_stable")]:
        d = npz(src)
        result = {}
        for pop, role in [("primary", 0), ("separate", 1)]:
            m = d["second"] == role
            a = {k: v[m] for k, v in d.items()}
            res = summarize(a)
            result[pop] = res
            info(
                label,
                pop,
                res["mean_per_game_gain"],
                res["arm"]["AB"]["leave_range"],
                res["arm"]["AB"]["split_half"],
            )
        report("checks_" + label, result)
    label = cuts(npz("raw"))
    d = npz("raw")
    result = {}
    for tag, sel in label.items():
        if not sel.any():
            continue
        # Compare the original and reassembled published decisions on the very same sample and noise.
        result[tag] = dict(
            n=int(sel.sum()),
            replay_diff=int((d["probe_replay"][sel] != d["probe_original"][sel]).sum()),
            packed_diff=int((d["probe_same"][sel] != d["probe_original"][sel]).sum()),
        )
    report("replay_by_group", result)


if __name__ == "__main__":
    run()
