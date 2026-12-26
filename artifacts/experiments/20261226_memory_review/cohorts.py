"""Reconstruct exactly which cells contributed, independently, from simulator-only labels. No model queries."""

from pathlib import Path
import numpy as np
from design import HERE as D, SOURCE

G = Path.home() / ".cache/saccade_runs"
A = G / "20261225_grown_together"


def align(s, world):
    native = np.load(A / f"{world}-02-places.npz")["rows"][:, :3].astype(int)
    np.testing.assert_array_equal(s[:, :3], native)
    print(world, len(native), "stored IDs and labels reproduce")


def craftax():
    out = []
    for g in range(89, 95):
        with np.load(SOURCE / f"batch-{g:06d}.npz") as f:
            z = {
                k: f[k]
                for k in f
                if k.startswith("ep_")
                or k in ("s_pos", "s_view", "s_light", "s_sleep")
                or k.endswith("_p")
                or k.endswith("_m")
            }
        cnt = z["ep_T"] + 1
        starts = np.r_[0, cnt.cumsum()]
        for j in range(24):
            n = 24 * (g - 89) + j
            ix = np.flatnonzero(z["ep_world"] == 2136 + n)
            sl = slice(starts[ix[0]], starts[ix[-1] + 1])
            life = np.repeat(z["ep_life"][ix], cnt[ix])
            L = len(life)
            pos = z["s_pos"][sl]
            block = z["s_view"][sl].reshape(-1, 63)
            covered = np.zeros_like(block, bool)
            covered[:, 31] = True
            for mob in ("zombies", "skeletons", "arrows", "cows"):
                here = z[f"s_{mob}_p"][sl] - pos[:, None] + (3, 4)
                u, k = np.nonzero(z[f"s_{mob}_m"][sl] & ((here >= 0) & (here < (7, 9))).all(-1))
                covered[u, here[u, k] @ [9, 1]] = True
            coords = pos[:, None] + np.stack(np.divmod(np.arange(63), 9), 1) - (3, 4)
            address = ((coords + 10) @ [128, 1]).ravel()
            assert coords.min() > -10 and coords.max() < 100
            order = np.argsort(address, kind="stable")
            key = address[order]
            time = order // 63
            show = ~covered.ravel()[order]
            count = np.arange(len(key))
            top = np.maximum.accumulate
            first = top(np.where(key != np.roll(key, 1), count, 0))
            start = first == count
            # Physical sighting even if the tile was covered, as the original judge does.
            last = np.where(start, -1, np.roll(time, 1))
            ago = time - last
            cross = (~start) & (life[last] != life[time])
            # Last unobstructed ground cue strictly before this one.
            clear = top(np.where(show, count, -1))
            p = np.r_[-1, clear[:-1]]
            tile = block.ravel()[order]
            prev = np.where(p < first, -1, tile[p])
            # The original labels treat negative terrain codes as missing.
            assert tile.min() >= 0
            changed = (prev >= 0) & (tile != prev) & show
            last_change = top(np.where(changed, count, -1))
            revised = last_change >= first
            d = np.r_[0, np.cumsum(show)]
            hist = d[count] - d[first]
            support = d[count] - d[np.maximum(first, last_change)]
            away = (ago > 8) | cross
            rank = np.select([~show, start, ~away, prev != tile, revised, cross], [-1, 5, 0, -1, 3, 2], 1)
            sortback = np.argsort(order)

            def grid(z):
                return z[sortback].reshape(L, 63)

            kind = grid(rank)
            rng = np.random.default_rng([7, n])
            t = np.unique(
                np.concatenate(
                    [
                        rng.permutation(np.flatnonzero(((kind == q).sum(1) >= threshold) & (np.arange(L) >= 8)))[
                            :num
                        ]
                        for q, threshold, num in ((1, 5, 16), (2, 5, 12), (3, 1, 16))
                    ]
                )
            )
            a, b = np.nonzero(kind[t] >= 0)
            stamp = t[a]
            pick = stamp * 63 + b
            at = sortback[pick]
            lt = np.where(p < first, -1, time[p])
            clear_gap = np.where(lt < 0, -1, time - lt)
            sun = z["s_light"][sl]
            bright = np.r_[0, np.cumsum(show & (sun[time] >= 0.5))]
            bright_hits = bright[count] - bright[np.maximum(first, last_change)]
            last_sun = np.where(lt < 0, -1, sun[lt])
            alive = np.arange(L) - np.repeat(np.r_[0, cnt[ix].cumsum()[:-1]], cnt[ix])
            extra = np.column_stack(
                [
                    np.full(len(pick), n),
                    stamp,
                    rank[at],
                    b,
                    life[stamp],
                    np.where(start, -1, ago)[at],
                    clear_gap[at],
                    cross[at],
                    hist[at],
                    support[at],
                    tile[at],
                    z["s_sleep"][sl][stamp],
                    np.r_[False, np.diff(z["s_sleep"][sl].astype(int)) == 1][stamp],
                    z["s_light"][sl][stamp],
                    last_sun[at],
                    bright_hits[at],
                    alive[stamp],
                ]
            ).astype(np.float32)
            out.append(extra)
    out = np.concatenate(out)
    names = "world t kind cell life lag unoccluded_gap cross previously_clear last_run terrain sleep sleep_onset light source_light sun_hits lived".split()
    align(out, "craftax")
    np.savez_compressed(D / "craftax_cells.npz", names=names, rows=out)
    for k in (0, 1, 2, 3, 5):
        m = out[:, 2] == k
        print(
            k,
            "n",
            m.sum(),
            "lag65",
            sum(m & (out[:, 5] >= 65)),
            "clear65",
            sum(m & (out[:, 6] >= 65)),
            "lag256",
            sum(m & (out[:, 5] >= 256)),
            "cross",
            sum(m & (out[:, 7] == 1)),
            "minority",
            sum(m & (out[:, 8] > 0) & (out[:, 9] < 0.05 * out[:, 8])),
        )


def maze():
    f = np.load(G / "20261223_maze_judge/panel/dev.npz")
    world, t, label, angle = [f[k] for k in ["cell_maze", "cell_t", "cell_label", "cell_angle"]]
    kind = np.select([label == 2, (label == 4) & (angle < 30), label == 4, label == 1], [0, 1, 4, 5], -1)
    cell = np.arange(len(kind)) % 81
    assert np.all(t.reshape(-1, 81).std(-1) == 0)
    size = np.array([9 if (int(g) + int(j)) % 2 == 0 else 15 for g, j in f["mazes"]])
    for i, (g, j) in enumerate(f["mazes"]):
        assert int(g) in (2, 3, 4, 5)
        with np.load(G / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as raw:
            assert size[i] == int(raw[f"{j}_size"])
    selected = kind >= 0
    out = np.column_stack([world, t, kind, cell, angle, size[world]])[selected].astype(np.float32)
    if (A / "maze-02-places.npz").exists():
        align(out, "maze")
    np.savez_compressed(D / "maze_cells.npz", rows=out, names="world t kind cell angle size".split())
    print("maze 0,1,2,3,4,5", np.bincount(kind[selected]))


if __name__ == "__main__":
    craftax()
    maze()
