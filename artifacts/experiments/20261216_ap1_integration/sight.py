"""A matched checkpoint-by-scene study and actual DEV gaze. Displayed cases are illustrative only."""

from .common import C, Data, G, OUT, Q, dump, measure, np
from .attention import coverage


def main():
    d = Data()
    x = dict(np.load(OUT / "head_panel.npz"))
    labels = np.concatenate([r["grid"].reshape(-1, 63) for r in G.episode_grids(d.l)])
    labels[:, 31] = 0
    f = d.starts[x["ep"]] + x["t"]
    centers = C.CENTRES.numpy()
    v = coverage(centers)
    mask = labels[f]
    ids = x["ep"]
    p = x["p"]
    panel = {}
    light = d.l["s_light"][f]
    near = np.max(abs(Q.OFF), axis=1) <= 2
    coverage_mask = v[:, :63]
    for i in range(10):
        record = {}
        for key, q in [("candidate", p[i, :, i]), ("all_final", p[9, :, i]), ("published", x["served"][i])]:
            z = q @ coverage_mask
            spatial = q.mean(0) @ coverage_mask
            w = {}
            for j, kind in enumerate(G.KINDS, 1):
                visible = mask == j
                for suffix, keep in [
                    ("", visible),
                    ("_near", visible & near),
                    ("_far", visible & ~near),
                    ("_night", visible & (light < 0.5)[:, None]),
                ]:
                    a, b = np.where(keep)
                    w[kind + suffix] = measure(ids[a], z[a, b], y=spatial[b]) if len(a) else None
            record[key] = w
        panel[i + 1] = record
    dump("targeted", panel)
    print("selected eye tracking test")
    for i, row in panel.items():
        print(
            i,
            [
                round(row["candidate"][k]["mean"], 3)
                for k in ["zombies", "zombies_far", "zombies_night", "skeletons", "arrows"]
            ],
        )
    # For each kind measure whether the chosen crop follows a screen position rather than the prior screen slot.
    # Demand exactly one visible animal of the kind on both frames and the same simulator identity.
    meta = {}
    source = d.l
    tape = d.tape
    seen = coverage(tape)
    all_ep = np.repeat(np.arange(len(d.ep)), d.lengths + 1)
    for k in ["zombies", "skeletons", "cows", "arrows"]:
        pos = source["s_" + k + "_p"].astype(int)
        rel = pos - source["s_pos"][:, None]
        vis = source["s_" + k + "_m"].astype(bool) & (np.abs(rel) <= [3, 4]).all(-1) & rel.any(-1)
        idx = vis.argmax(1)
        here = rel[np.arange(len(rel)), idx]
        slot = 31 + here @ [9, 1]
        # Restrict identity to continuing slots moving at most one cell in world space.
        where = pos[np.arange(len(pos)), idx]
        valid = vis.sum(1) == 1
        match = (
            valid[1:]
            & valid[:-1]
            & (all_ep[1:] == all_ep[:-1])
            & (idx[1:] == idx[:-1])
            & (slot[1:] != slot[:-1])
            & (abs(where[1:] - where[:-1]).sum(1) <= 1)
        )
        a = np.flatnonzero(match) + 1
        for name, pick in [
            ("all", a),
            ("fixed_camera", a[(source["s_pos"][a] == source["s_pos"][a - 1]).all(1)]),
        ]:
            if not len(pick):
                continue
            meta[k + "_" + name] = dict(
                now_vs_repeat=measure(all_ep[pick], seen[pick, slot[pick]], y=seen[pick - 1, slot[pick]]),
                now_vs_old_place=measure(all_ep[pick], seen[pick, slot[pick]], y=seen[pick, slot[pick - 1]]),
            )
    dump("tracking", meta)
    print("moving zombies", meta["zombies_fixed_camera"])
    # Real DEV examples. Pick six distinct episodes by labeled circumstance and lighting, independent of gaze.
    gen = np.random.default_rng(18711)
    z = labels == 1
    sk = labels == 3
    cow = labels == 2
    valid = np.arange(len(tape)) > d.starts[all_ep]
    risk = d.l["s_body"][:, 0] <= 3
    chosen = []
    for title, eligible in [
        ("Nearby zombie", (z & near).any(1) & ~risk),
        ("Distant zombie", z.any(1) & ~(z & near).any(1)),
        ("In danger", risk & (z & near).any(1)),
        ("Skeleton", sk.any(1) & ~z.any(1)),
        ("Cow", cow.any(1) & ~(z | sk).any(1)),
        ("No creatures", (labels == 0).all(1)),
    ]:
        pick = int(
            gen.choice(
                np.flatnonzero(
                    valid
                    & eligible
                    & (source["s_light"] > 0.72)
                    & ~np.isin(all_ep, [r["ep"] for r in chosen])
                )
            )
        )
        idx = int(all_ep[pick])
        t = int(pick - d.starts[idx])
        chosen.append(
            dict(
                label=title,
                ep=idx,
                t=t,
                fix=tape[pick],
                kinds=labels[pick],
                health=int(source["s_body"][pick, 0]),
            )
        )
    dump("illustrations", chosen)


if __name__ == "__main__":
    main()
