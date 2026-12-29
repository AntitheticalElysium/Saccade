"""Intervention after an identical prefix. Does trusting subsequent motion help earlier relationships?"""

import time, json, sys
import torch, numpy as np
from unittest.mock import patch
import landmarks as Z
import relation as K
import interval_eval as I
from walk_data import TIMES, E, ROOT, RUN, RAY, turn
from cohort import O, N
from hidden import l2, unit, angle
from collections import defaultdict

GROUPS = (*I.IC.TEST, *I.EXTRA)
FOLDER = Z.FOLDER / "resurvey"
FOLDER.mkdir(exist_ok=True)


def prepare():
    with patch.object(Z, "OTHERS", GROUPS):
        # The replacement function receives OTHERS by reference in landmarks.prepare.
        Z.prepare()


def top(p, n, slots, cuts):
    # Overlap and exact displacement are privileged and confined to this one diagnostic.
    js = np.arange(len(n))[:, None, None]
    actual = p["pose"]
    depth = p["correct"]
    q = TIMES[::8][None, :, None]
    anchor = actual[js, slots]
    now = actual[js, q]
    view = n[js, q]
    where = n[js, slots]
    expect = turn(view[..., 2] - now[..., 2], anchor[..., :2] - now[..., :2])
    truth = (expect - where[..., :2] + view[..., :2]).astype("float32")

    def point(t, coord, indices):
        d = depth[js, t][..., indices]
        rel = RAY[indices] * d[..., None]
        xy = turn(coord[..., 2, None], rel[..., :2]) + coord[..., None, :2]
        return np.concatenate([xy, rel[..., 2:]], -1), (d > 0.1) & (d < 16)

    a, ok = point(slots, anchor, O)
    b, good = point(q, now, N)
    shared = (
        (((a[..., None, :] - b[..., None, :, :]) ** 2).sum(-1) < 0.42**2) & ok[..., None] & good[..., None, :]
    )
    matches = np.minimum(shared.any(-1).sum(-1), shared.any(-2).sum(-1))
    return torch.from_numpy(truth), torch.from_numpy((matches >= 5) & (q > cuts[:, None, None]))


def scene(g, i, raw, src, data):
    v = Z.pairing(g, i, raw, data, None, src)
    cuts = np.array([I.boundary(g, k) for k in v["j"]]) + 1
    # Last visible frame strictly before the cut. Both gone for the next 65 or more.
    use = (v["cut"] <= cuts) & (v["q"] - cuts >= 64)
    return {k: z[use] for k, z in v.items()} | {"boundary": cuts[use]}


def location(positions, index, query, pose):
    return turn(-pose[index, query, 2], positions - pose[index, query, :2])


@torch.no_grad()
def run(groups):
    tic = time.monotonic()
    for g in groups:
        raw = E.sensor(g)
        baseline = K.CE.supplied(g, "poor")
        recovered = K.CE.supplied(g, "good_late")
        pop, rho = K.CE.static(RUN / f"population{g}.npz")
        cut = np.array([I.boundary(g, j) for j in range(24)])
        for j, u in enumerate(cut):
            np.testing.assert_allclose(
                baseline["pose"][j, : u + 1], recovered["pose"][j, : u + 1], rtol=0.0, atol=1.0e-6
            )
        exact, selected = top(raw, recovered["pose"], recovered["s"][:, ::8], cut)
        stats = {}
        for i, seed in enumerate(E.SEEDS):
            for src in ("estimated", "correct"):
                record = scene(g, i, raw, src, baseline)
                j = record["j"]
                t = record["q"]
                b = record["boundary"]
                s = record["s"]
                k = record["k"]
                current = record["archive"]
                label = record["ids"]
                true = np.load(E.OUT / f"survey{g}.npz")["xyz"][j[:, None], label, :2]
                original = np.load(E.OUT / f"survey{g}.npz")["pose"][j, t]
                objective = turn(-original[:, None, 2], true - original[:, None, :2])
                dist = record["distance"]
                assert np.max(abs(l2(objective[:, 0] - objective[:, 1]) - dist)) < 0.001

                def file(name, v):
                    stats[f"{i}_{src}_{name}"] = v

                for name in ("j", "s", "ids", "q", "maze", "boundary", "correct"):
                    file(name, record[name])
                file(
                    "n_oracle",
                    ((TIMES[None, ::8, None] < t[:, None, None]) & selected.numpy()[j]).sum((1, 2)),
                )
                assert np.max(abs(current - scene(g, i, raw, src, recovered)["archive"])) < 0.001
                for mode in ("time", "persistent-linked"):
                    net, _ = K.restore(mode, seed)
                    scales = K.temperature(mode, seed)

                    def setout(cd, p):
                        z = K.online(net, p, (pop[i], rho))

                        def query(event):
                            a = np.repeat(j, 2)
                            now = np.repeat(event, 2)
                            return (
                                K.read(net, scales, p, z, a, s.flatten(), now, True)
                                .numpy()
                                .reshape(len(j), 2, 2)
                            )

                        raw_shift = query(t)
                        lock = query(b)
                        return raw_shift, lock

                    obs = {}
                    for case, data in [
                        ("poor", baseline),
                        ("recovered", recovered),
                        ("correspondence", recovered),
                    ]:
                        params = K.CE.params(net, data, src, i, TIMES[::8])
                        if case == "correspondence":
                            altered = torch.where(selected[..., None], exact, params[2])
                            params = (*params[:2], altered, *params[3:])
                        update, locked = setout(case, params)
                        if case == "poor":
                            saved = locked
                        else:
                            np.testing.assert_allclose(saved, locked, rtol=0, atol=0.0001)
                        obs[case] = (current + update, data["pose"])
                    obs["freeze"] = (current + saved, recovered["pose"])
                    obs["file"] = (current, recovered["pose"])
                    for case, (positions, poses) in obs.items():
                        use = location(positions, j[:, None], t[:, None], poses)
                        error = np.abs(l2(use[:, 0] - use[:, 1]) - dist)
                        file(mode + "_" + case + "_distance", error)
                        file(mode + "_" + case + "_to_camera", l2(use - objective).mean(1))
                        file(mode + "_" + case + "_bearing", angle(use, objective).mean(1))
        np.savez(FOLDER / f"{g}.npz", **stats)
        print(g, len(stats["0_estimated_j"]), round(time.monotonic() - tic, 1), flush=True)


def tab(groups, title):
    files = defaultdict(list)
    for g in groups:
        with np.load(FOLDER / f"{g}.npz") as s:
            for k, v in s.items():
                files[k].append(v)
    joined = {k: np.concatenate(v) for k, v in files.items()}
    out = {}
    for src in ("estimated", "correct"):
        get = lambda k: np.stack([joined[f"{i}_{src}_{k}"] for i in range(2)])
        maze = get("maze")[0]
        q = get("q")[0]
        assert np.array_equal(q, get("q")[1])
        order = np.argsort(-q)
        _, which = np.unique(np.c_[maze, get("ids")[0]][order], axis=0, return_index=True)
        for label, pick in [
            ("all", maze >= 0),
            ("one", np.isin(np.arange(len(maze)), order[which])),
            ("overlap", get("n_oracle")[0] > 0),
        ]:
            z = out[src + "-" + label] = dict(worlds=len(np.unique(maze[pick])), pairs=int(pick.sum()))
            for mode in ("time", "persistent-linked"):
                for metric in ("distance", "to_camera", "bearing"):
                    error = lambda k: get(mode + "_" + k + "_" + metric)[:, pick]
                    avg = lambda x: E.interval(x.mean(0), maze[pick])
                    r = z[mode + "_" + metric] = {
                        k: avg(error(k)) for k in ("poor", "recovered", "freeze", "file", "correspondence")
                    }
                    for before, after in [
                        ("freeze", "recovered"),
                        ("poor", "recovered"),
                        ("freeze", "correspondence"),
                        ("recovered", "correspondence"),
                    ]:
                        r[before + "_to_" + after] = avg(error(before) - error(after))
            if src == "estimated":
                y = z["persistent-linked_distance"]
                print(
                    title,
                    label,
                    z["pairs"],
                    z["worlds"],
                    np.round(y["freeze_to_recovered"], 4),
                    np.round(y["poor_to_recovered"], 4),
                    np.round(y["recovered_to_correspondence"], 4),
                    flush=True,
                )
    (ROOT / f"resurvey_{title}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if "prepare" in sys.argv:
        prepare()
    if "grade" in sys.argv:
        run(GROUPS)
        tab(GROUPS, "all")
        tab(I.IC.TEST, "first")
        tab(I.EXTRA, "last")
