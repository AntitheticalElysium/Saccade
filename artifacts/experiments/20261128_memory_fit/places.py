"""Will a place-keyed associative memory fit AP1? Part 1, the data (CPU, no model).

From the simulator labels of every TRAIN and DEV episode (positions and the 7x9 block view), per episode and per
frame:
- the number of distinct world cells seen so far (the patterns a per-location memory must hold; Vector-HaSH recalls
  perfectly up to Nh patterns and degrades gracefully after);
- the number of distinct player positions (the patterns a per-view memory such as World-T3's must hold);
- archived revisits: a visible cell seen before but not in the last W frames (W = 2, the guaranteed recent frames;
  W = 8, the native temporal window), with their gap and the store size at that moment;
- content changes: a re-sighted cell whose block differs from its last sighting (what an unweighted least-squares
  write averages away).
    JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python artifacts/experiments/20261128_memory_fit/places.py
"""
import importlib, json, time
from pathlib import Path
import numpy as np

PR = importlib.import_module("artifacts.experiments.20261123_place_read.place_read")
HERE = Path(__file__).resolve().parent
KR, KC = PR.KR.numpy(), PR.KC.numpy()              # map cell k -> (row - 3, col - 4) from the player
SIZE, WINDOWS = 64, (2, 8)
GAPS = [3, 9, 17, 33, 65, 129, 257, 513, 1025, 10 ** 9]
NH = [256, 342, 512, 1024, 2048, 4096]


def orientation(L, n=200):
    """Share of overlapping cells whose block agrees between consecutive frames, for (row, col) = pos and swapped."""
    out = {}
    for name, (a, b) in {"pos=(row,col)": (0, 1), "pos=(col,row)": (1, 0)}.items():
        agree = total = 0
        so = np.r_[0, np.cumsum(L["ep_T"] + 1)]
        for e in range(n):
            s, T = so[e], int(L["ep_T"][e])
            for t in range(1, T + 1):
                d = L["s_pos"][s + t] - L["s_pos"][s + t - 1]
                if not d.any():
                    continue
                dr, dc = int(d[a]), int(d[b])
                v0, v1 = L["s_view"][s + t - 1], L["s_view"][s + t]
                r0, c0 = np.meshgrid(np.arange(7), np.arange(9), indexing="ij")
                r1, c1 = r0 - dr, c0 - dc
                ok = (r1 >= 0) & (r1 < 7) & (c1 >= 0) & (c1 < 9)
                agree += int((v0[r0[ok], c0[ok]] == v1[r1[ok], c1[ok]]).sum()); total += int(ok.sum())
        out[name] = agree / max(total, 1)
    return out


def episode(pos, view):
    """Per-frame records for one episode: pos [T+1, 2] (row, col), view [T+1, 7, 9]."""
    last = np.full((SIZE, SIZE), -1, np.int64)
    block = np.full((SIZE, SIZE), -128, np.int64)
    seen = 0
    places = set()
    rows = []
    for t in range(len(pos)):
        r, c = pos[t, 0] + KR, pos[t, 1] + KC
        inb = (r >= 0) & (r < SIZE) & (c >= 0) & (c < SIZE)
        r, c, k = r[inb], c[inb], np.flatnonzero(inb)
        b = view[t].reshape(-1)[k].astype(np.int64)
        prev = last[r, c]
        new = prev < 0
        gap = np.where(new, -1, t - prev)
        changed = ~new & (block[r, c] != b)
        rows.append((t, seen, int(inb.sum()), int(new.sum()), gap[~new], changed[~new], len(places)))
        seen += int(new.sum())
        places.add((int(pos[t, 0]), int(pos[t, 1])))
        last[r, c] = t
        block[r, c] = b
    return rows, seen, len(places)


def quant(x):
    x = np.asarray(x)
    return {q: float(np.quantile(x, q)) for q in (0.5, 0.9, 0.99, 1.0)} | {"mean": float(x.mean())} if len(x) else {}


def split(name):
    L = dict(np.load(PR.S.LABELS / f"s0_{name}_labels.npz"))
    so = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    ep = {"T": [], "cells": [], "places": []}
    store_at_frame, visible, new_cells = [], [], []
    arch = {w: {"n": 0, "store": [], "gap": [], "changed": 0} for w in WINDOWS}
    resighted = changed_all = 0
    for e in range(len(L["ep_T"])):
        s, T = so[e], int(L["ep_T"][e])
        rows, cells, places = episode(L["s_pos"][s:s + T + 1].astype(np.int64), L["s_view"][s:s + T + 1])
        ep["T"].append(T); ep["cells"].append(cells); ep["places"].append(places)
        for t, store, vis, nnew, gap, ch, npl in rows:
            store_at_frame.append(store); visible.append(vis); new_cells.append(nnew)
            resighted += len(gap); changed_all += int(ch.sum())
            for w in WINDOWS:
                a = gap > w
                arch[w]["n"] += int(a.sum())
                arch[w]["store"].append(np.full(int(a.sum()), store))
                arch[w]["gap"].append(gap[a])
                arch[w]["changed"] += int(ch[a].sum())
    store_at_frame = np.array(store_at_frame)
    res = {"episodes": len(ep["T"]), "frames": int(len(store_at_frame)),
           "episode_length": quant(ep["T"]),
           "distinct_cells_per_episode": quant(ep["cells"]),
           "distinct_player_positions_per_episode": quant(ep["places"]),
           "store_size_at_frame_cells": quant(store_at_frame),
           "frames_with_store_at_most": {n: float((store_at_frame <= n).mean()) for n in NH},
           "episodes_with_cells_at_most": {n: float((np.array(ep["cells"]) <= n).mean()) for n in NH},
           "visible_cells_per_frame": quant(visible),
           "new_cells_per_frame": quant(new_cells),
           "resighted_cells": resighted,
           "resighted_changed_share": changed_all / max(resighted, 1),
           "archived": {}}
    for w in WINDOWS:
        st = np.concatenate(arch[w]["store"]); gp = np.concatenate(arch[w]["gap"])
        edges = [w + 1] + [g for g in GAPS if g > w + 1]
        res["archived"][f"window_{w}"] = {
            "cells": arch[w]["n"], "per_frame": arch[w]["n"] / len(store_at_frame),
            "changed_share": arch[w]["changed"] / max(arch[w]["n"], 1),
            "gap": quant(gp),
            "gap_histogram_edges": edges,
            "gap_histogram": np.histogram(gp, bins=edges)[0].tolist(),
            "store_at_revisit": quant(st),
            "revisits_with_store_at_most": {n: float((st <= n).mean()) for n in NH}}
    return res, L


def main():
    t0 = time.time()
    out = {}
    for name in ("train", "dev"):
        res, L = split(name)
        out[name] = res
        print(name, json.dumps({k: res[k] for k in ("episodes", "frames", "distinct_cells_per_episode")}), flush=True)
    out["orientation_check_dev"] = orientation(L)
    out["seconds"] = time.time() - t0
    (HERE / "places.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["orientation_check_dev"]), round(out["seconds"]), "s", flush=True)


if __name__ == "__main__":
    main()
