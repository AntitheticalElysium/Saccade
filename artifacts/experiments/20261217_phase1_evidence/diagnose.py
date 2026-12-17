"""Conditional action of each read on the next physical draw and the propagation of remaining errors."""

from .common import K, np, info, report, npz, save, samples, torch, cohort, reader, AM, name
from .effects import Cluster
from .capture import restore


def cuts(d):
    real = d["probe_actual"] == d["truth"]
    latest = d["probe_last_sensor"] == d["truth"]
    eligible = (d["n_A"] > 0) & (d["covered"] > 0)
    mixed = d["n_B"] > 0
    stable = d["old"] < 0
    return dict(
        all=d["t"] > 0,
        both=eligible & mixed,
        has_A=eligible,
        has_B=mixed,
        A_only=eligible & ~mixed,
        B_only=mixed & ~eligible,
        no_AB=~(eligible | mixed),
        unsupported=d["n"] == 0,
        exact_context=(d["n_unclassified"] == 0) & (d["n"] > 0),
        sensor_correct=real,
        source_correct=latest,
        both_correct=real & latest,
        sensor_miss=~real,
        source_miss=~latest,
        high_load=d["distinct"] > 256,
        low_load=d["distinct"] <= 256,
        familiar_pose=d["same_camera"],
        shifted=~d["same_camera"],
        pose_differs_from_t_minus_five=d["moved"],
        night=d["dark"] == 1,
        day=d["dark"] == 0,
        short=d["delay"] <= 64,
        long=d["delay"] > 64,
        high_stale=d["A_mass"] + d["B_mass"] >= 0.5,
        low_stale=d["A_mass"] + d["B_mass"] < 0.2,
        middle=(d["A_mass"] + d["B_mass"] >= 0.2) & (d["A_mass"] + d["B_mass"] < 0.5),
        latest_seen_sharp=d["latest_sharp"] == 1,
        latest_only_coarse=d["latest_sharp"] == 0,
        stone=(d["old"] == 4) & (d["truth"] == 7),
        wood=(d["old"] == 5) & (d["truth"] == 2),
        other_changes=~(((d["old"] == 4) & (d["truth"] == 7)) | ((d["old"] == 5) & (d["truth"] == 2)))
        & ~stable,
    )


def stratum(d, pop):
    sub = {k: v[pop] for k, v in d.items()}
    masks = cuts(sub)
    values = {}
    ks = [
        "F",
        "A",
        "B",
        "AB",
        "table",
        "table_AB",
        "latest_pose",
        "latest",
        "clear",
        "last_raw",
        "stale",
        "neutral",
        "whole_empty",
        "no_recent",
        "zero_record",
        "clear_no_record",
        "clear_no_recent",
    ]
    for key in ks:
        if key + "_hit" in sub:
            values[key] = sub[key + "_hit"].mean(1)
    results = {}
    for label, mask in masks.items():
        if not mask.any():
            continue
        c = Cluster(sub["episode"], mask)
        a, b, f, ab = [values[k] for k in ("A", "B", "F", "AB")]
        what = {
            "A_marginal": c.calc((a + ab) / 2, (b + f) / 2),
            "B_marginal": c.calc((b + ab) / 2, (a + f) / 2),
        }
        for k, v in values.items():
            what[k] = c.calc(v, values["F"])
        what["table_after_edits"] = c.calc(values["table_AB"], ab)
        what["clear_over_revised"] = c.calc(values["clear"], ab)
        what["F_old"] = c.calc(sub["F_old"].mean(1))
        what["AB_old"] = c.calc(sub["AB_old"].mean(1))
        what["AB_mse"] = c.calc(sub["AB_mse"].mean(1), sub["F_mse"].mean(1))
        what["AB_first"] = c.calc(sub["AB_first"].mean(1), sub["F_first"].mean(1))
        results[label] = what
    return results


def detail(d, pop):
    sub = {k: v[pop] for k, v in d.items()}
    true = sub["truth"][:, None]
    prev = sub["old"][:, None]
    base = sub["F_hit"]
    old = sub["F_old"]
    fail = ~base
    x = sub["AB_hit"]
    last = sub["latest_hit"]
    n = len(base) * K
    table = dict(observations=n, n=len(sub["i"]), episodes=len(set(sub["episode"])))
    for k in [
        "F",
        "A",
        "B",
        "AB",
        "table",
        "table_AB",
        "clear",
        "latest_pose",
        "latest",
        "last_raw",
        "whole_empty",
        "neutral",
        "stale",
        "no_recent",
        "zero_record",
        "clear_no_record",
        "clear_no_recent",
    ]:
        full = sub[k + "_hit"]
        yes = sub[k + "_first"]
        stale = sub[k + "_old"]
        pred = sub[k + "_hard"][:, :K]
        first = sub[k + "_early"][:, :K]
        assert (full == (pred == true)).all() and (stale == (pred == prev)).all()
        wrong = ~full
        table[k] = dict(
            hits=full.sum(),
            old_errors=stale.sum(),
            other_errors=(wrong & ~stale).sum(),
            new_rescues=(fail & full).sum(),
            lost=(base & wrong).sum(),
            old_rescues=(old & full).sum(),
            nonold_rescues=(fail & ~old & full).sum(),
            old_into_wrong_other=(old & wrong & ~stale).sum(),
            first_hits=yes.sum(),
            first_correct_now_wrong=(yes & wrong).sum(),
            first_wrong_now_correct=(~yes & full).sum(),
            changed_into_old=((first != prev) & stale).sum(),
            old_from_first=((first == prev) & stale).sum(),
            distinct_open=(wrong.any(1)).sum(),
            wrong_all=wrong.all(1).sum(),
            majority_wrong=(wrong.sum(1) > K / 2).sum(),
            fails_with_sensor_error=((sub["probe_actual"] != sub["truth"])[:, None] & wrong).sum(),
            fails_no_donor=((sub["n"] == 0)[:, None] & wrong).sum(),
            fails_source_error=((sub["probe_last_sensor"] != sub["truth"])[:, None] & wrong).sum(),
        )
    table["breakdown"] = dict(
        only_joint=(~sub["A_hit"] & ~sub["B_hit"] & x & fail).sum(),
        A_alone=(sub["A_hit"] & ~sub["B_hit"] & fail).sum(),
        B_alone=(sub["B_hit"] & ~sub["A_hit"] & fail).sum(),
        either=(sub["A_hit"] & sub["B_hit"] & fail).sum(),
        all_still_wrong=(~last & ~sub["clear_hit"] & ~x & fail).sum(),
        residual_responds_to_no_cache=(~x & ~last & ~sub["clear_hit"] & sub["clear_no_recent_hit"]).sum(),
        residual_responds_to_no_record=(~x & ~last & ~sub["clear_hit"] & sub["clear_no_record_hit"]).sum(),
    )
    k = "clear"
    labels = np.stack(
        [np.repeat(sub["old"], K), np.repeat(sub["truth"], K), sub[k + "_hard"][:, :K].flatten()], 1
    )
    who, count = np.unique(labels[labels[:, 1] != labels[:, 2]], axis=0, return_counts=True)
    table["residual_classes"] = [
        (list(map(name, w)), int(j)) for w, j in sorted(zip(who, count), key=lambda x: -x[1])[:14]
    ]
    for key, a in [("AB", x), ("clear", sub["clear_hit"]), ("latest", last)]:
        c = Cluster(sub["episode"], np.ones(len(a), bool))
        table[key]["error_fraction_reduced"] = float((a.sum() - base.sum()) / fail.sum())
        table[key]["error_versus_empty"] = c.calc(a.mean(1), sub["whole_empty_hit"].mean(1))
    return table


@torch.no_grad()
def original(d):
    # Distinguish source and finite distribution errors from the original draw only.
    pop = d["second"] == 0
    sub = {k: v[pop] for k, v in d.items()}
    x = samples()
    i = sub["i"]
    c = sub["slot"]
    target = sub["truth"]
    r = reader("cpu")
    views = x["generated_p"][i]
    pred = r(torch.tensor(np.c_[x["prior_p"][i, c], x["prior_v"][i]]).half())["terr"].argmax(1).numpy()
    labels = cohort()
    g = AM.G.episode_grids(labels)
    prev = []
    delta = []
    from .common import RUN

    for e, t in zip(sub["episode"], sub["t"]):
        prev.append(restore(RUN / f"encoded_{e:04d}.pt")["p"][t - 1].float().numpy())
        pos = g[e]["pos"]
        delta.append(pos[t] - pos[t - 1])
    same, confident, motion = AM.movements(torch.tensor(np.stack(prev)), torch.tensor(views), np.array(delta))
    diagnostics = {}
    for key, k in [
        ("all", np.ones(len(i), bool)),
        ("motion_correct", same),
        ("motion_wrong", ~same),
        ("confident_right", same & confident),
        ("confident_wrong", ~same & confident),
    ]:
        need = sub["probe_original"] != target
        if not k.any():
            continue
        diagnostics[key] = dict(
            cells=k.sum(),
            observed_errors=(need & k).sum(),
            prior_hurts=((~need) & (pred != target) & k).sum(),
            prior_helps=(need & (pred == target) & k).sum(),
            replayed_wrong=(k & (sub["probe_same"] != target)).sum(),
            AB_same_hits=(k & sub["AB_same"]).sum(),
            F_rate=sub["F_hit"][k].mean(),
            AB_rate=sub["AB_hit"][k].mean(),
        )
    return diagnostics


def run():
    d = npz("raw")
    s = npz("raw_stable")
    groups = {"primary": d["second"] == 0, "separate": d["second"] == 1}
    table = {key: stratum(d, k) for key, k in groups.items()}
    report("subgroups", table)
    side = {key: detail(d, k) for key, k in groups.items()}
    side["motion_original"] = original(d)
    report("mechanisms", side)
    for key, k in groups.items():
        info(key, side[key]["breakdown"])
        info(
            "hits",
            [(arm, side[key][arm]["hits"]) for arm in ["F", "A", "B", "AB", "table", "clear", "latest"]],
        )
    for tag, data in [("stable", s), ("target", d)]:
        a = cuts(data)
        info(tag, "size", len(data["t"]), "eligible", a["both"].sum())
        save("cuts_" + tag, **a)


if __name__ == "__main__":
    run()
