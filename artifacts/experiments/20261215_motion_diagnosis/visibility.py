"""How much of the missed path was already knowable, and how does fresh game versus fresh game compare?"""

import numpy as np
from .trajectory import select
from .attribute import labels
from .metrics import read, load, estimate, dump, eq, until, DELTA
from saccade import data as D, train as T


def main():
    cfg = T.load_cfg()
    games = {e.key: (e.shard, e.slot) for e in D.load_split(cfg)["dev"]}
    starts = {q["key"]: q["offset"] for q in read("extra_games")}
    x = select(False, True)
    ep = x["episode"][:, 0]
    z = load("stochastic")
    idx = np.argsort(z["episode"]).repeat(2)
    ref = z["step"][idx, 1:]
    ends = z["end"][idx, 1:]
    native = x["native_step"]
    step = x["actual"]
    miss = ~eq(step, native)
    first = miss & until(miss)
    live = first & until(x["native_stop"])
    ok = until(~eq(ref, step[:, None])) & until(ends)
    k = (ok & eq(ref, native[:, None])).sum(1)

    # Entire paths encoded as categorical values, with one absorbing symbol after termination.
    def encode(delta, stop):
        code = (delta[..., 0] * 3 + delta[..., 1] + 5) * until(stop)
        return (code.astype("int64") * (10 ** np.arange(15))).sum(-1)

    ra = encode(ref, ends)
    ma = encode(native, x["native_stop"])
    seen = (ma[:, None] == ra[:, :63]).any(1)
    rr = ra[:, :, None] == ra[:, None, :]
    np.testing.assert_array_equal(rr[::2], rr[1::2])
    null = (rr.sum(-1) > 1).mean(1)
    cross = (~eq(native[:, None], ref) & until(x["native_stop"])[:, None] & until(ends)).any(2).mean(1)
    both = []
    for j in range(1, 64):
        other = np.roll(ref, j, 1)
        lim = until(ends) & np.roll(until(ends), j, 1)
        both.append((~eq(ref, other) & lim).any(-1).mean(1))
    result = {
        "path_under_63": estimate(ep, seen, b=null),
        "new_game": estimate(ep, cross, b=np.mean(both, 0)),
    }
    cause, cell, terrain, changed = labels(x, True)
    active = cause != "other"
    with np.load(T.ROOT / cfg["memory"]["sensor"] / "s0_dev_labels.npz") as f:
        pos = f["s_pos"].astype(int)
        tiles = f["s_view"].reshape(len(pos), -1)
        starts0 = dict(zip(zip(f["ep_shard"], f["ep_slot"]), np.r_[0, np.cumsum(f["ep_T"] + 1)[:-1]]))
        bases = np.array([starts0[games[e]] + starts[e] for e in ep])
        past = bases[:, None] + np.arange(96)
        target = pos[bases[:, None] + 95 + np.arange(15)] + np.stack([cell // 9 - 3, cell % 9 - 4], -1)
        diff = target[:, :, None] - pos[past][:, None]
        visible = (np.abs(diff) <= [3, 4]).all(-1)
        last = np.where(visible, np.arange(96), -1).max(-1)
        age = 95 - last
        location = np.take_along_axis(diff, last.clip(min=0)[:, :, None, None], axis=2)[:, :, 0]
        index = (31 + location @ [9, 1]).clip(0, 62)
        old = tiles[bases[:, None] + last.clip(min=0), index]
        stable = (old == terrain) & (last >= 0)
    # Was a missing observation absent from the life as well as the truncated context?
    older = np.zeros(first.shape, bool)
    for i, e in enumerate(ep):
        previous = pos[starts0[games[e]] : bases[i]]
        if len(previous):
            older[i] = (np.abs(target[i, :, None] - previous) <= [3, 4]).all(-1).any(-1)
    right = eq(x["actual"], x["native_step"])
    partial = until(~right)
    occ = None
    if "--occupancy" in __import__("sys").argv:
        occ = np.zeros(first.shape)
        real_occ = occ.copy()
        for i, seed in enumerate([73034, 94673]):
            o = load(f"occupancy_{seed}")
            rows = np.lexsort((o["h"], o["episode"])).reshape(-1, 15)
            real_occ[i::2] = np.take_along_axis(o["real"][rows], cell[i::2, :, None], axis=-1).squeeze(-1)
            occ[i::2] = np.take_along_axis(o["dream"][rows], cell[i::2, :, None], axis=-1).squeeze(-1)
    terrain_hit = np.take_along_axis(x["sub_class"], cell[..., None], 2)[..., 0] == terrain
    real_hit = np.take_along_axis(x["sub_real_class"], cell[..., None], 2)[..., 0] == terrain
    rescued = np.take_along_axis(x["sub_hit"], cell[..., None], 2)[..., 0]
    if occ is not None:
        # Scoring only. Use the installed engine's solidity labels. Sleep and off-direction
        # outcomes are excluded. No such labels determine any generated movement.
        from craftax.craftax_classic.constants import SOLID_BLOCKS, BlockType

        solid = [*np.asarray(SOLID_BLOCKS).tolist(), BlockType.OUT_OF_BOUNDS.value]

        def free(classes, occupancy):
            ground = np.take_along_axis(classes, cell[..., None], 2)[..., 0]
            return ~np.isin(ground, solid) & (occupancy < 0.5)

        appears_free = free(x["sub_class"], occ)
        real_free = free(x["sub_real_class"], real_occ)
        ref_move = step.any(-1)
        world_move = native.any(-1)
        result["rule_control"] = estimate(ep, real_free == ref_move, active & (cause != "sleep"))
    for name, q in [
        ("all", first),
        ("live", live),
        ("direction_non_sleep", first & (cause != "sleep")),
        ("unobserved", first & (last < 0)),
        ("known_stable", first & stable),
        ("unseen_whole_life", first & (last < 0) & ~older),
        ("changed_since", first & (last >= 0) & ~stable),
        ("never_unsupported", first & (last < 0) & (k == 0)),
        ("stable_unsupported", first & stable & (k == 0)),
        ("no_support", first & (k == 0)),
        ("no_support_moves", first & (k == 0) & (cause == "moved")),
        ("no_support_terrain", first & (k == 0) & (cause == "terrain")),
        ("frequent", first & (k >= ok.sum(1) * 0.1)),
        ("creature", first & (cause == "creature")),
        (
            "no_support_consensus",
            first
            & (k == 0)
            & ~np.maximum.accumulate(
                (~eq(x["native_step"], DELTA[x["native_tok"]]))
                | (~eq(x["native_step"], DELTA[x["native_cls"]])),
                axis=1,
            ),
        ),
    ]:
        mask = active & q

        def count(a):
            return int((mask & a).sum())

        data = dict(
            n=int(mask.sum()),
            seen=count(last >= 0),
            never=count(last < 0),
            absent_whole_life=count((last < 0) & ~older),
            at_root=count(age == 0),
            same_ground=count(stable),
            unseen_in_8=count(stable & (age >= 8)),
            recent_ground=count(stable & (age < 8)),
            terrain_missed=count(~terrain_hit),
            seen_ground_missed=count(stable & ~terrain_hit),
            well_readable=count(stable & ~terrain_hit & real_hit),
            restored=count(rescued),
            clear_effect=count(rescued & stable & ~terrain_hit & real_hit),
            previously_correct=count(np.arange(15) == 0),
            after_prior_visible=count(visible[:, :, -1] & stable),
        )
        if occ is not None:
            tested = cause != "sleep"
            data["awake"] = count(tested)
            data["accords_with_dream"] = count((appears_free == world_move) & tested)
            data["accords_with_real"] = count((real_free == ref_move) & tested)
            data["supported_both"] = count((appears_free == world_move) & (real_free == ref_move) & tested)
            data["apparent_blocker"] = count((occ >= 0.5) & (cause == "moved"))
            data["apparent_blocker_stable"] = count((occ >= 0.5) & (cause == "moved") & stable & terrain_hit)
        result[name] = data
    for name, mask in [
        ("never", last < 0),
        ("life_never", (last < 0) & ~older),
        ("older", (last < 0) & older),
        ("known", stable),
        ("visible", stable & (age == 0)),
        ("changed", (last >= 0) & ~stable),
        ("archive", stable & (age >= 8)),
        ("recent", stable & (age > 0) & (age < 8)),
    ]:
        risk = active & partial & mask
        result["rate_" + name] = estimate(ep, first, risk)
        # First deviation per path assigned to exactly one visibility group.
        physical_miss = ok & ~eq(ref, step[:, None])
        result["excess_" + name] = estimate(
            ep, (live & active & mask).any(1), b=(physical_miss & (active & mask)[:, None]).any(2).mean(1)
        )
    for phase, seen0 in [("unseen", last < 0), ("previous", stable), ("altered", (last >= 0) & ~stable)]:
        for outcome in ["terrain", "creature", "moved", "sleep"]:
            subset = seen0 & (cause == outcome)
            result[phase + "_" + outcome] = estimate(
                ep, (live & subset).any(1), b=(physical_miss & subset[:, None]).any(2).mean(1)
            )
    # Root-level descriptive subsets chosen only by ground truth. The real commands can
    # depend on observations after the branch. These are not randomized contrasts.
    for group, keep in [
        ("context", (active & (last < 0)).sum(1) == 0),
        ("lifetime", (active & (last < 0) & ~older).sum(1) == 0),
        ("visible", (active & (age != 0)).sum(1) == 0),
        ("known_stable", (active & ~stable).sum(1) == 0),
    ]:
        for which, subset in [("all_known", keep), ("other", ~keep)]:
            risk = subset & active.any(1)
            result[group + "_" + which] = dict(
                against_tape=estimate(ep, live.any(1), risk, b=physical_miss.any(2).mean(1)),
                vs_new_game=estimate(ep, cross, risk, b=np.mean(both, 0)),
                support=estimate(ep, seen, risk, b=null),
            )
    dump("visibility", result)
    print(result["path_under_63"], result["new_game"], result["no_support"])


if __name__ == "__main__":
    main()
