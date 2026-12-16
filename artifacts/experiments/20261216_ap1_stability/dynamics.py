"""Compare entity survival and appearance over the shared starts. A nearby same-type sighting is not an ID."""

from .base import A, C, OUT, np, measure, output, parts, write


def shift(x, y):
    return (x == y).all(-1)


def indicators(x):
    # Simulator slot array -> observed count incl. simultaneous occupants and excluding the centre.
    return ((x >= 0) & (x != 31)).sum(-1)


def meanlive(val, mask):
    return (val * mask).sum(1) / mask.sum(1).clip(min=1)


def dynamics():
    g = parts("game")
    z = np.load(OUT / "kinds.npz")
    d = A.load_parts("dream", 24)
    ep = z["ep"]
    samples = ("sample", "prior", "sensed")
    game_live = A.through(g["dead"][:, 0, 1:])
    truths = g["move"][:, 0, 0]
    paths = {
        k: dict(live=A.through(d[k + "_death"]), no_miss=(np.cumsum(~shift(truths, d[k + "_step"]), 1) == 0))
        for k in samples
    }
    report = {}
    for j, typ in enumerate(C.G.KINDS, 1):
        actual = g[typ][:, 0, 1:]
        real = indicators(actual)
        average = meanlive(real, game_live)
        n0 = (z["previous"] == j).sum(1)
        lay = np.arange(15)
        read = (z["real"] == j).sum(-1)
        this = {}
        ranges = {
            "all": lay >= 0,
            "initial": lay == 0,
            "2-4": (lay >= 1) & (lay < 4),
            "5-8": (lay >= 4) & (lay < 8),
            "9-15": lay >= 8,
        }
        for k in samples:
            n = (z[k] == j).sum(-1)
            soft = z[k + "_prob"][..., j].sum(-1, dtype=float)
            keep = paths[k]["live"] & (game_live.sum(1) > 0)
            r = {}
            for field, valid in ranges.items():
                mask = valid[None] & keep
                r[field] = dict(
                    count=measure(ep, n, mask, average),
                    vs_observed=measure(ep, n, mask, read),
                    score=measure(ep, soft, mask, z["real_prob"][..., j].sum(-1, dtype=float)),
                    matched_count=measure(ep, n, mask & paths[k]["no_miss"], average),
                    known=measure(ep, n, mask & (n0 > 0)[:, None], average),
                    new=measure(ep, n, mask & (n0 == 0)[:, None], average),
                    vs_empty=measure(ep, n, mask & paths["prior"]["live"], (z["prior"] == j).sum(-1)),
                )
            this[k] = r
        report[typ] = this
        print(
            typ,
            [
                (
                    k,
                    round(r["count"]["mean"], 3),
                    round(r["count"]["reference"], 3),
                    round(r["vs_observed"]["reference"], 3),
                )
                for k, r in this["sample"].items()
            ],
        )
    write("dynamics", report)
    # Causal-support panels. Use the generated *preceding* destination. Preserve the common displacement prefix.
    rows = np.arange(len(ep))[:, None]
    nr = np.arange(15)[None, :]
    move = d["action"]
    eligible = (move >= 1) & (move <= 4)
    cells = np.array([31, 30, 32, 22, 40])[np.where(eligible, move, 0)]
    before = np.concatenate((z["previous"][:, None], z["truth"][:, :-1]), 1)
    seen = before[rows, nr, cells]
    target_mob = (seen >= 1) & (seen <= 3)
    game_path = shift(g["move"][:, 0, 1:], truths[:, None])
    common = A.through(~game_path) & game_live
    rng = common.sum(1)
    game_move = g["move"][:, 0, 1:].any(-1)
    game_p = (common * game_move).sum(1) / rng.clip(min=1)
    # Check creature support immediately before each command. Any occupancy other than arrows.
    any_occupied = np.zeros_like(common)
    for typ in C.G.KINDS[:3]:
        any_occupied[:, :, 1:] |= (g[typ][:, 0, 1:, :-1] == cells[:, None, 1:, None]).any(-1)
    any_occupied[:, :, 0] = target_mob[:, 0, None]
    occ_p = (common * any_occupied).sum(1) / rng.clip(min=1)
    first = {}
    for tag in samples:
        prior = np.concatenate((z["previous"][:, None], z[tag][:, :-1]), 1)
        at = prior[rows, nr, cells]
        occupied = (at >= 1) & (at <= 3)
        real = truths.any(-1)
        chosen = d[tag + "_step"].any(-1)
        same = shift(truths, d[tag + "_step"])
        risk = eligible & A.through(~same) & paths[tag]["live"]
        later = risk & (nr > 0)
        miss = risk & ~same
        unsupported = miss & (rng > 0) & np.where(chosen, game_p == 0, game_p == 1)
        cause = dict()
        for label, mask in [
            ("all", later),
            ("confirmed_open", later & (rng >= 32) & (game_p == 1)),
            ("confirmed_block", later & (rng >= 32) & (game_p == 0)),
            ("mobile", later & (rng >= 32) & (occ_p > 0) & (occ_p < 1)),
            ("missing_in_dream", later & target_mob & ~occupied),
            ("extra_in_dream", later & ~target_mob & occupied),
            ("misses", miss),
            ("unsupported", unsupported),
        ]:
            cause[label] = dict(
                n=int(mask.sum()),
                mean_occupancy=measure(ep, occupied, mask, occ_p),
                motion=measure(ep, chosen, mask, game_p),
                accuracy=measure(ep, same, mask),
                real_occupancy=measure(ep, target_mob, mask),
                real_motion=measure(ep, real, mask),
                camera_errors_with_mob_absent=int((mask & target_mob & ~occupied & ~same).sum()),
                camera_errors_with_mob_added=int((mask & ~target_mob & occupied & ~same).sum()),
                ghost_move=int((mask & chosen & occupied).sum()),
                ghost_real_move=int((mask & real & target_mob).sum()),
                lost_per_type=[int((mask & (seen == j) & ~occupied & ~same).sum()) for j in [1, 2, 3]],
                gained_per_type=[int((mask & (at == j) & ~target_mob & ~same).sum()) for j in [1, 2, 3]],
            )
        first[tag] = cause
        print(
            tag,
            [
                (k, v["n"], v["camera_errors_with_mob_absent"], v["camera_errors_with_mob_added"])
                for k, v in cause.items()
            ],
        )
    write("collisions", first)
    output("complete")


if __name__ == "__main__":
    dynamics()
