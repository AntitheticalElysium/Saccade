"""Judge-only destination labels for first misses where the recorded agent actually moved."""

from .stats import OUT, P
from .audit import resolve
import numpy as np


def main():
    out = {}
    for name in ("native", "learned", "spatial", "rope"):
        rows = []
        stable = 0
        total = 0
        for seed in P.SEEDS:
            x = dict(np.load(OUT / f"cell_{seed}.npz"))
            ref = dict(np.load(resolve(OUT / f"dream_{seed}_ordinary.npz")))
            mask = (ref["driver"] == name) & (ref["policy"] == "sample")
            get = lambda k: x[name + "_" + k]
            assert np.array_equal(x["ep"], ref["episode"][mask])
            same = np.ones(len(x["ep"]), bool)
            for k in ("fix", "ended", "step"):
                y = get(k)
                same &= (y == ref[k][mask]).reshape(len(y), -1).all(1)
            for ep in np.unique(x["ep"]):
                ids = np.where(x["ep"] == ep)[0]
                assert np.array_equal(x["h"][ids], np.arange(1, 33))
                total += 1
                stable += int(same[ids].all())
                missed = ids[(get("step")[ids] != x["actual"][ids]).any(-1)]
                if not len(missed):
                    continue
                j = missed[0]
                delta = x["actual"][j]
                if not delta.any() or get("step")[j].any():
                    continue
                # The game map's central cell and camera convention belong only to this assignment of causes.
                target = int(31 + delta[0] * 9 + delta[1])
                hit = get("hit")[j]
                score = get("correct")[j]
                raw = get("source_hit")[j]
                mass = get("sources")[j]
                assert not raw[0]
                rows.append(
                    dict(
                        h=int(x["h"][j]),
                        ep=str(ep),
                        seed=seed,
                        archive_path_to_error=bool(same[ids[ids <= j]].all()),
                        target=target,
                        any=bool(hit.any()),
                        ahead=bool(hit[target]),
                        centre=bool(hit[31]),
                        best=int(score.argmax()),
                        at_target=float(score[target]),
                        before=float(mass[0]),
                        real=float(mass[1]),
                        light=bool(raw[2]),
                        full=bool(raw[1]),
                        classes=[int(get(k)[j, target]) for k in ("class", "real_class")],
                    )
                )
        summary = {"same_complete_paths": stable, "all_paths": total}
        for h in [15, 32]:
            take = [r for r in rows if r["h"] <= h]
            summary[str(h)] = dict(
                n=len(take),
                **{
                    k: sum(r[k] for r in take)
                    for k in ("archive_path_to_error", "any", "ahead", "centre", "light", "full")
                },
                same_terrain_class=sum(r["classes"][0] == r["classes"][1] for r in take),
                ahead_only_when_class_agrees=sum(
                    r["classes"][0] == r["classes"][1] and r["ahead"] for r in take
                ),
                top_at_target=sum(r["best"] == r["target"] for r in take),
                means=[float(np.mean([r[k] for r in take])) for k in ("before", "at_target", "real")],
            )
        print(name, summary)
        out[name] = dict(summary=summary, details=rows)
    P.dump(OUT / "cell_stats.json", out)


if __name__ == "__main__":
    main()
