"""Offline only. Decompose first motion errors into a wrong draw and an internal disagreement."""

import sys
import numpy as np
from .metrics import DELTA, eq, estimate, read, dump, until
from .trajectory import select


def labels(x, extra):
    from saccade import data as D, train as T

    cfg = T.load_cfg()
    if extra:
        groups = {r["key"]: ("dev", r["offset"] + 96) for r in read("extra_games")}
    else:
        spec = read("../../20261211_orthogonal_place/run/panels")["panels"]
        groups = {}
        for tag in ("ordinary", "load", "replicate"):
            panel = spec[tag]
            entries = sorted(
                panel["items"][:32] if tag == "ordinary" else panel["items"], key=lambda e: e["length"]
            )
            for i, item in enumerate(entries):
                groups[item["key"]] = (
                    panel["split"],
                    128 if tag == "ordinary" else entries[i // 4 * 4]["length"] - 32,
                )
    eps = x["episode"][:, 0]
    causes = np.full(x["h"].shape, "unknown", dtype="U12")
    terrain = np.full(x["h"].shape, -1, int)
    acted = np.full(x["h"].shape, False)
    # Geometry and game entity labels are used only in this offline score.
    d = np.asarray([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])[np.clip(x["action"], 0, 4)]
    j = 31 + 9 * d[..., 0] + d[..., 1]
    for s in ("dev", "monitor"):
        ix = np.array([i for i, e in enumerate(eps) if groups[e][0] == s], int)
        if not len(ix):
            continue
        split = "dev" if s == "dev" else "train"
        games = {e.key: (e.shard, e.slot) for e in D.load_split(cfg)[s]}
        with np.load(T.ROOT / cfg["memory"]["sensor"] / f"s0_{split}_labels.npz") as f:
            offsets = dict(zip(zip(f["ep_shard"], f["ep_slot"]), np.r_[0, np.cumsum(f["ep_T"] + 1)[:-1]]))
            times = np.array([offsets[games[eps[i]]] + groups[eps[i]][1] - 1 for i in ix])[
                :, None
            ] + np.arange(x["h"].shape[1])
            pos = f["s_pos"]
            view = f["s_view"].reshape(len(pos), -1)
            start = pos[times].astype(int)
            assert np.array_equal(pos[times + 1], x["real_pos"][ix])
            assert np.array_equal(pos[times + 1] - start, x["actual"][ix])
            target = start + d[ix]
            terrain[ix] = view[times, j[ix]]
            previous = target - pos[times - 1]
            acted[ix] = terrain[ix] != view[times - 1, 31 + 9 * previous[..., 0] + previous[..., 1]]
            asleep = f["s_sleep"][times]
            mobs = np.zeros(times.shape, bool)
            for species in ("skeletons", "zombies", "cows"):
                mobs |= (
                    f["s_" + species + "_m"][times] & eq(f["s_" + species + "_p"][times], target[:, :, None])
                ).any(-1)
            causes[ix] = np.select(
                [
                    ~((x["action"][ix] > 0) & (x["action"][ix] < 5)),
                    x["actual"][ix].any(-1),
                    asleep.astype(bool),
                    mobs,
                ],
                ["other", "moved", "sleep", "creature"],
                "terrain",
            )
    return causes, j, terrain, acted


def describe(x, h, extra, meta):
    cause, cell, terrain, terrain_changed = [q[:, :h] for q in meta]
    ep = x["episode"][:, 0]

    def a(k):
        return x[k][:, :h]

    truth = a("actual")
    native = a("native_step")
    mode = a("mode_on_native")
    inside = a("six_on_native")
    camera = DELTA[a("native_tok")]
    tiles = DELTA[a("native_cls")]
    valid = a("native_conf")
    miss = ~eq(native, truth)
    mismatch = ~eq(camera, native) | ~eq(tiles, native)
    strong = valid & ~eq(camera, native)
    risk = until(miss)
    first = risk & miss
    through = until(a("native_stop"))
    ok = risk & through
    assert np.array_equal(a("trigger"), strong & until(strong))
    assert np.array_equal(a("native_pose") - native.cumsum(1), a("real_pos") - truth.cumsum(1))
    blind = DELTA[a("blind_cam")[:, :, -1]]
    info = {
        "paths": len(ep),
        "first": int(first.sum()),
        "before_stop": int((first & through).sum()),
        "disagreements_first": int((first & mismatch).sum()),
        "both_full_prefix_and_step_in_agreement": int(
            (first & ~np.maximum.accumulate(mismatch, axis=1)).sum()
        ),
        "first_confident_error": int((first & strong).sum()),
        "prior_confident_error": int((first & np.maximum.accumulate(strong, axis=1) & ~strong).sum()),
        "first_after_first_step": int(first[:, 1:].sum()),
        "median_first": float(np.median(a("h")[first])) if first.any() else None,
    }

    def stats(name, mask):
        vals = {
            "n": int(mask.sum()),
            "games": len(set(ep[np.where(mask)[0]])),
            "movement_step_hit": int((eq(native, truth) & mask).sum()),
            "prior_mode_hit": int((eq(mode, truth) & mask).sum()),
            "six_hit": int((eq(inside, truth) & mask).sum()),
            "blind_camera_hit": int((eq(blind, truth) & mask).sum()),
            "camera_hit": int((eq(camera, truth) & mask).sum()),
            "both_follow_prior": int((~mismatch & mask).sum()),
            "confident_and_follow_prior": int((valid & ~mismatch & mask).sum()),
            "both_follow_real": int((eq(camera, truth) & eq(tiles, truth) & mask).sum()),
            "changed_terrain": int((terrain_changed & mask & (cause != "other")).sum()),
        }
        if extra and mask.any():
            on_real = a("sub_source_hit")[:, :, 1]
            np.testing.assert_array_equal(a("sub_source_hit")[:, :, 0], ~miss)

            def tokens(k):
                return np.take_along_axis(a("sub_" + k), cell[:, :, None], axis=2).squeeze(-1)

            vals.update(
                real_hit=int(on_real[mask].sum()),
                light_hit=int(a("sub_source_hit")[:, :, 2][mask].sum()),
                center_hit=int(a("sub_hit")[:, :, 31][mask].sum()),
                at_destination_hit=int(tokens("hit")[mask].sum()),
                mean_target_p_after=float(tokens("correct")[mask].mean()),
                mean_target_p_before=float(a("sub_sources")[:, :, 0][mask].mean()),
                after_real=float(a("sub_sources")[:, :, 1][mask].mean()),
                real_terrain_hit=int((tokens("real_class")[mask] == terrain[mask]).sum()),
                dream_terrain_hit=int((tokens("class")[mask] == terrain[mask]).sum()),
                terrain_same_reader=int((tokens("class")[mask] == tokens("real_class")[mask]).sum()),
                swapped_and_terrain_correct=int((mask & tokens("hit") & (tokens("class") == terrain)).sum()),
            )
            if (cause[mask] == "other").any():
                for key in (
                    "at_destination_hit",
                    "mean_target_p_after",
                    "real_terrain_hit",
                    "dream_terrain_hit",
                    "terrain_same_reader",
                    "swapped_and_terrain_correct",
                ):
                    vals.pop(key)
        info[name] = vals

    directional_first = first & (cause != "other")
    stats("directional_first", directional_first)
    stats("first_all", first)
    stats("first_before_sampled_stop", first & through)
    stats("first_if_no_prior_image_mismatch", first & until(mismatch))
    stats("first_if_cameras_agreed", first & ~np.maximum.accumulate(mismatch, axis=1))
    stats("first_confident", a("trigger") & risk)
    stats("triggered", a("trigger"))
    stats("all", np.ones_like(first, bool))
    if extra:
        t = np.take_along_axis(a("sub_hit"), cell[..., None], axis=2)[..., 0]
        others = (a("sub_hit").sum(-1) - t) / 80
        info["destination_vs_other"] = estimate(ep, t, directional_first, b=others)
        info["only_destination"] = int((directional_first & t & (others == 0)).sum())
        info["first_corrected"] = estimate(ep, a("sub_source_hit")[:, :, 1], first)
        info["where_real_works"] = estimate(ep, t, directional_first & a("sub_source_hit")[:, :, 1])
        info["preceding_input"] = dict(
            quantile=estimate(ep, a("sub_source_hit")[:, :, 1], risk & (cause != "other"), b=~miss),
            changed_on_right_step=estimate(ep, ~t, risk & ~miss & (cause != "other")),
            changed_on_wrong_step=estimate(ep, t, directional_first),
        )
        # Which screen positions matter without assuming that the chosen neighbour is special?
        info["single_swaps"] = a("sub_hit")[first].sum(0).astype(int).tolist()
        info["on_first"] = dict(
            typical=float(np.median(a("sub_sources")[:, :, 0][first])),
            true=float(np.median(a("sub_sources")[:, :, 1][first])),
        )
        for s in (73034, 94673):
            stats(f"first_{s}", first & (a("seed") == s))
    for label in ("moved", "terrain", "sleep", "creature", "other"):
        stats(label, first & (cause == label))
        stats("prior_" + label, risk & (cause == label))
    for j in ("native", "inside", "mode", "delay"):
        step = a(j + "_step")
        first_miss = ~eq(step, truth) & until(~eq(step, truth))
        info[j + "_errors"] = {
            lab: int((first_miss & (cause == lab)).sum())
            for lab in ("moved", "terrain", "sleep", "creature", "other")
        }
    for name, sel in [
        ("active_risk", risk & (cause != "other")),
        ("first_no_difference", risk & until(mismatch) & (cause != "other")),
        ("active_live", ok & (cause != "other")),
        ("blind_probe", risk & (cause != "other") & ~miss),
    ]:
        info[name] = {
            v: estimate(ep, eq(y, truth), sel, b=eq(native, truth))
            for v, y in [("mode", mode), ("six", inside), ("blind", blind), ("visual", camera)]
        }
        info[name]["six_mode"] = estimate(ep, eq(inside, truth), sel, b=eq(mode, truth))
    for arm in ("error", "inside", "mode", "delay", "address", "visual"):
        pair = eq(DELTA[a(arm + "_tok")], camera) & eq(DELTA[a(arm + "_cls")], tiles)
        pair = ~np.maximum.accumulate(~pair, axis=1)
        # This slice conditions on post-intervention images, so it is descriptive only.
        acc = a(arm + "_archive_correct") / a("archive").clip(min=1)
        ref = a("native_archive_correct") / a("archive").clip(min=1)
        info[arm + "_archive_identical_shifts"] = estimate(ep, acc, a("archive") * pair, b=ref)
        info[arm + "_through_stop"] = estimate(
            ep, (eq(a(arm + "_step"), truth) | ~through).all(1), b=(~miss | ~through).all(1)
        )
    return info


def main():
    extra = "extra" in sys.argv
    x = select("--partial" in sys.argv, extra)
    meta = labels(x, extra)
    r = {}
    for h in [15] if extra else [15, 32]:
        z = describe(x, h, extra, meta)
        r[h] = z
        print(h, z["first_all"], z["native_errors"])
    if "--partial" not in sys.argv:
        dump("first_extra" if extra else "first", r)


if __name__ == "__main__":
    main()
