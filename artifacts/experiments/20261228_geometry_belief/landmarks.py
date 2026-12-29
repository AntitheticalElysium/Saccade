"""Keep the same two reports while allowing older spatial evidence to be reinterpreted.
All interventions operate on the prefix available to the question. No changes to training or the actor.
"""

from pathlib import Path
import json, sys, time
from collections import defaultdict
import numpy as np
import torch
from torch import nn
import relation as K, relation_eval as Q
from walk_data import E, ROOT, RUN, TIMES, turn, RAY
from survey import RAW, PICK, OUT, targets
import hidden_sensory, stored, decode
import trust as T
from hidden import unit, l2
from variants import replacement

OTHERS = (140, 141, 130, 131)
FOLDER = OUT / "gaps"


def prepare():
    for g in OTHERS:
        dst = OUT / f"survey{g}.npz"
        if dst.exists():
            continue
        with np.load(RAW / f"raw-{g:05d}.npz") as d:
            scores = [targets(d, j) for j in range(24)]
        assert all(q["wrong"] < 0.02 * (q["wall"] + q["floor"]) for x, q in scores)
        with dst.with_suffix(".tmp").open("wb") as f:
            np.savez(f, **{k: np.stack([x[k] for x, q in scores]) for k in scores[0][0]})
        dst.with_suffix(".tmp").replace(dst)
    stored.prepare(OTHERS)
    compute = replacement(
        hidden_sensory.run,
        [
            ("for g in [2, 3, 4, 5]:", "for g in OTHERS:"),
            (
                'assert np.array_equal(hit[PICK].numpy(), ref["ray"][order, (g - 2) * 24 + lane])',
                "assert hit.dtype == torch.bool",
            ),
        ],
        OTHERS=OTHERS,
    )
    compute()


def pairing(g, i, truth, body, archive, source):
    sensor = np.load(OUT / f"survey{g}.npz")
    age = sensor["when"]
    xy = sensor["where"]
    strong = sensor["noticed"] < 1500
    seen = (age >= 65) & strong & sensor["present"] & (l2(xy) > 0.05)
    a, b = np.triu_indices(6, 1)
    eligible = seen[:, :, a] & seen[:, :, b] & ((unit(xy)[:, :, a] * unit(xy)[:, :, b]).sum(-1) < 0.5)
    lane, time, idx = np.where(eligible)
    j = lane[:, None]
    q = PICK[time]
    label = np.stack([a[idx], b[idx]], -1)
    vanished = q[:, None] - age[j, time[:, None], label] + 1
    before = vanished.max(-1)
    assert np.all(q - before >= 64)
    code = np.load(hidden_sensory.ROOT / f"{g}-{decode.SEEDS[i]}.npz")["reports"]
    s, k, match = code[j, vanished - 1, label].transpose(2, 0, 1)
    # Older views take part only if selected by the sensory reader.
    assert (s < vanished).all()
    same = (code[j, q[:, None], label, :2] == np.stack([s, k], -1)).all((1, 2))
    pose = body["pose"][j, s]
    surface = turn(pose[..., 2], RAY[k, :2] * truth[source][j, s, k, None]) + pose[..., :2]
    stamps = TIMES[::8]
    x = sensor["all_counts"]
    touched = x[np.arange(24)[:, None, None], body["s"][:, ::8]] > 0
    later = (stamps[None] >= before[:, None]) & (stamps[None] < q[:, None])
    consult = touched[j, :, :, label].any((1, 3))
    separate = ~(later & consult).any(1)
    rel = xy[j, time[:, None], label]
    distance = l2(rel[:, 0] - rel[:, 1])
    # A second judge follows the two exact old rays instead of using object centers.
    exact = truth["pose"][j, s]
    actual = turn(exact[..., 2], RAY[k, :2] * truth["correct"][j, s, k, None]) + exact[..., :2]
    rays = l2(actual[:, 0] - actual[:, 1])
    return dict(
        maze=g * 24 + lane,
        j=lane,
        q=q,
        s=s,
        k=k,
        ids=label,
        archive=surface,
        cut=before,
        isolated=separate,
        correct=match.all(1),
        unchanged=same,
        distance=distance,
        rays=rays,
        goal=(sensor["goal"][lane, time, None] == label).any(1),
    )


@torch.no_grad()
def act(net, stamp, p, active, rows):
    j, t, u, s = [rows[k] for k in ("j", "q", "cut", "s")]
    v = active[j, u]
    h = active[j, t]
    peer = (j + 2) % 24  # same size, distinct world, identical elapsed prefix boundaries
    wrong = v + (active[peer, t] - active[peer, u])
    history = T.trace(active[:, TIMES[::8]], *p[2:])
    basis = p[0][0]
    linked = getattr(net, "link", False)

    def response(matrix, ask, confidence_at):
        key = basis[s]
        if linked:
            key = (key - basis[ask, None]) / np.sqrt(2.0)
        signal = key @ matrix.mT
        n = (confidence_at - 130) // 8
        xf = T.features(history[j, n.clip(min=0)][:, None].expand(-1, 2, -1), signal, matrix[:, None])
        k = T.readout(xf.flatten(0, 1), stamp)["selected"].view(len(n), 2, 1)
        k[n < 0] = 0
        return (signal * k).numpy(), signal.numpy()

    live, raw = response(h, t, t)
    snapshot, early = response(v, u, u)
    clock, raw_clock = response(v, t, u)
    gate, _ = response(v, t, t)
    donor, _ = response(wrong, t, u)
    place = rows["archive"]
    span = lambda point: l2(point[:, 0] - point[:, 1])
    a = dict(
        base=span(place),
        current=span(place + live),
        held=span(place + snapshot),
        later_clock=span(place + clock),
        later_gain=span(place + gate),
        other=span(place + donor),
        raw=span(place + raw),
        raw_early=span(place + early),
    )
    # Same old field, changed date. In the raw linked read the common component cancels.
    check = np.max(abs(span(place + raw_clock) - a["raw_early"]))
    assert check < 1.0e-5, check
    return a


def store(groups, regimes):
    FOLDER.mkdir(exist_ok=True)
    models = Q.options()
    tic = time.monotonic()
    for g in groups:
        truth = E.sensor(g)
        pop, rho = K.CE.static(RUN / f"population{g}.npz")
        for cond in regimes:
            body = K.CE.supplied(g, cond)
            for name in ("estimated", "correct"):
                dest = FOLDER / f"{g}_{cond}_{name}.npz"
                if dest.exists():
                    continue
                keep = {}
                for i in range(2):
                    rows = pairing(g, i, truth, body, None, name)
                    keep.update({f"{i}_{k}": v for k, v in rows.items()})
                    for mode in ["time", "linked", "persistent", "persistent-linked"]:
                        m, stamp = models[mode, i]
                        p = K.CE.params(m, body, name, i, TIMES[::8])
                        stream = K.online(m, p, (pop[i], rho))
                        responses = act(m, stamp, p, stream, rows)
                        keep.update({f"{i}_{mode}_{k}": v for k, v in responses.items()})
                with dest.with_suffix(".tmp").open("wb") as f:
                    np.savez(f, **keep)
                dest.with_suffix(".tmp").replace(dest)
            print(g, cond, round(time.monotonic() - tic, 1), flush=True)


def merged(groups, cond, src):
    v = defaultdict(list)
    for g in groups:
        with np.load(FOLDER / f"{g}_{cond}_{src}.npz") as a:
            for k, r in a.items():
                v[k].append(r)
    return {k: np.concatenate(x) for k, x in v.items()}


def report(groups, tag, regimes):
    doc = {}
    for cond in regimes:
        for src in ("estimated", "correct"):
            z = merged(groups, cond, src)
            col = lambda key: np.stack([z[f"{i}_{key}"] for i in range(2)])
            maze = z["0_maze"]
            assert np.array_equal(z["1_maze"], maze)
            # Do not give frequently repeated questions sole control of the result.
            _, idx = np.unique(np.c_[maze, z["0_ids"], z["0_cut"]], axis=0, return_index=True)
            match = col("correct").all(0)
            selections = {
                "all": maze >= 0,
                "isolated": z["0_isolated"],
                "one_per_gap": np.isin(np.arange(len(maze)), idx),
                "non_goals": ~z["0_goal"],
            }
            records = doc[cond + "-" + src] = dict(
                both_classified=float(match.mean()), same_file=float(col("unchanged").mean())
            )
            for which, pick in selections.items():
                group = maze[pick]
                x = records[which] = dict(n=int(pick.sum()), walks=len(np.unique(group)))
                for mode in ("time", "linked", "persistent", "persistent-linked"):
                    get = lambda kind: col(mode + "_" + kind)[:, pick]
                    err = lambda kind: np.abs(get(kind) - col("distance")[:, pick])

                    def stat(v):
                        return E.interval(v.mean(0), group)

                    new = err("current")
                    tab = x[mode] = {k: stat(err(k)) for k in ["base", "current", "held", "later_clock"]}
                    for k in ["base", "held", "later_clock", "later_gain", "other"]:
                        tab[k + "_to_now"] = stat(err(k) - new)
                    tab["raw_change"] = stat(err("raw_early") - err("raw"))
                    tab["fits"] = (err("held") - new).mean(1).tolist()
                    tab["vs_original"] = stat(
                        np.abs(col("time_current")[:, pick] - col("distance")[:, pick]) - new
                    )
                    tab["ray_change"] = stat(
                        np.abs(get("held") - col("rays")[:, pick])
                        - np.abs(get("current") - col("rays")[:, pick])
                    )
                if which in ("all", "isolated") and src == "estimated":
                    print(
                        tag,
                        cond,
                        which,
                        len(group),
                        *[
                            np.round(x[m]["held_to_now"], 4)
                            for m in ("time", "persistent", "persistent-linked")
                        ],
                        flush=True,
                    )
            if tag == "dev":
                original = json.loads((ROOT / "hidden.json").read_text())[cond + "-" + src]["pair_all"][
                    "length"
                ]
                for t, k in [("frozen", "held"), ("calibrated", "current")]:
                    assert abs(records["all"]["time"][k][0] - original[t]["error"][0]) < 1e-5
            if tag == "dev" and src == "estimated":
                ref = json.loads((ROOT / "relation_dev.json").read_text())["objects"][
                    cond + "-persistent-linked"
                ]["pair_all"]["length"]
                for t, k in [("frozen", "held"), ("calibrated", "current")]:
                    assert abs(records["all"]["persistent-linked"][k][0] - ref[t]["error"][0]) < 1.0e-5
    (ROOT / f"landmarks_{tag}.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    for label in sys.argv[1:]:
        if label == "prepare":
            prepare()
        else:
            groups = {"dev": E.DEV, "turns": (130, 131), "probe": (140, 141), "both": OTHERS}[label]
            cases = ("poor", "good")
            store(groups, cases)
            report(groups, label, cases)
