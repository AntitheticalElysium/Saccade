"""Evaluate the single- and two-endpoint interpretations in the same registered walks."""

from pathlib import Path
import numpy as np
import time, sys, torch, json, copy
from collections import defaultdict
import relation as K
from relation import L, W, E, R, CE, ROOT, B, walk
from walk_data import TIMES, RUN
import hidden as H
import instrument_check as IC
import transfer
from unittest.mock import patch
from variants import replacement


def options():
    return {
        (mode, i): (K.restore(mode, seed)[0], K.temperature(mode, seed))
        for mode in ["time", *K.MODES]
        for i, seed in enumerate(E.SEEDS)
    }


def available(groups):
    if tuple(groups) == tuple(E.DEV):
        return W.old_queries()
    return transfer.panel(groups)[0]


def frame(mode, d, g, rows, source, p, net, latent, stamp, arr):
    j, s, k, t, c = rows[rows[:, 0] == g, 1:].T
    pos = d["pose"]
    loc = W.RAY[k] * arr[source][j, s, k, None]
    xy = W.turn(pos[j, s, 2], loc[:, :2]) + pos[j, s, :2]
    old = pos[j, t]
    hit = lambda off: walk.project(xy + off, loc[:, 2], old, c).astype("float64")
    straight = K.read(net, stamp, p, latent, j, s, t, False).numpy()
    tempered = K.read(net, stamp, p, latent, j, s, t, True).numpy()
    return dict(t=t, s=s, maze=g * 24 + j, bare=hit(0), raw=hit(straight), calibrated=hit(tempered))


def summarize(groups):
    out = {}
    for kind in ("raw", "calibrated"):
        results = {}
        for name in ["time", *K.MODES]:
            blocks = []
            for i in range(2):
                cases = groups[name, i]
                blocks.append({k: np.concatenate([r[k] for r in cases]) for k in cases[0]})
            mask = blocks[0]["maze"]
            ref = blocks[0]["bare"]
            value = np.stack([q[kind] for q in blocks])
            if name == "time":
                original = value
            results[name] = dict(
                n=len(mask),
                base=E.interval(ref, mask),
                accuracy=E.interval(value.mean(0), mask),
                gain=E.interval(value.mean(0) - ref, mask),
                vs_origin=E.interval((value - original).mean(0), mask),
                by_seed=(value - ref).mean(1).tolist(),
            )
        out[kind] = results
    return out


def hidden_joint():
    # Use the exact same date selection and visibility predicates as hidden.compute.
    def old_answer(net, p, latent, lane, source, frame):
        return K.read(net, stamps["current"], p, latent, lane, source, frame, True)

    import inspect

    original = inspect.getsource(H.compute)
    block = original[original.index("        def query") : original.index("        ask = np.arange")]
    stamps = {}
    lines = [
        (
            "pop = CE.sequence(c, m.head.softmax(0).view(1, 4, 1, 1), (static[0][i], static[1]))",
            "pop = joint(m, c, (static[0][i], static[1]))",
        ),
        ("raw = (pop[j, q] @ key[..., None]).squeeze(-1)", "raw = read(m,None,c,pop,j,s,q,False)"),
        (
            block,
            """        def query(index, t):
            return old_answer(m,c,pop,j[index],s[index],t).numpy()

""",
        ),
    ]
    return replacement(H.compute, lines, joint=K.online, read=K.read, old_answer=old_answer), stamps


@torch.no_grad()
def judge(group, check=False):
    chosen = dict(dev=E.DEV, probe=[140, 141], turns=[130, 131], sensor=IC.TEST)
    groups = chosen[group]
    cases = available(groups)
    models = options()
    opts = {}
    detail = {}
    tic = time.monotonic()
    if group == "dev":
        pairs, stamp = hidden_joint()
    for condition in W.CONDITIONS + IC.NEW if group == "sensor" else W.CONDITIONS:
        acc = defaultdict(lambda: defaultdict(list))
        unseen = defaultdict(list)
        for g in groups:
            data = CE.supplied(g, condition)
            truth = E.sensor(g)
            pop, rho = CE.static(RUN / f"population{g}.npz")
            for (mode, i), (net, calibration) in models.items():
                for source in W.SIGNALS:
                    p = CE.params(net, data, source, i, TIMES[::8])
                    z = K.online(net, p, (pop[i], rho))
                    out = frame(mode, data, g, cases, source, p, net, z, calibration, truth)
                    acc[source][mode, i].append(out)
                    if check:
                        validate_mode(net, p, z, pop[i], rho)
            if group == "dev":
                sensor = dict(np.load(E.OUT / f"survey{g}.npz"))
                for i, k in enumerate(E.SEEDS):
                    for mode in ["time", *K.MODES]:
                        model, mem = models[mode, i]
                        family = {("time", i): model, ("shared", i): L.restore("shared", k)[0]}
                        stamp["current"] = mem
                        pair = pairs(
                            g,
                            condition,
                            "estimated",
                            i,
                            sensor,
                            truth,
                            (pop, rho),
                            data,
                            family,
                            R.selected(),
                        )
                        unseen[mode, i].append(pair)
            print(group, condition, g, round(time.monotonic() - tic, 1), flush=True)
        for src in W.SIGNALS:
            key = condition + "-" + src
            q = opts[key] = summarize(acc[src])
            print(key, [round(v["accuracy"][0], 4) for v in q["calibrated"].values()], flush=True)
            if condition in W.CONDITIONS and group != "sensor":
                before = json.load(open(ROOT / f"trust_{group}.json"))[key]["selected"]["score"][0]
                assert abs(q["calibrated"]["time"]["accuracy"][0] - before) < 0.0001
        if group == "dev":
            for mode in ["time", *K.MODES]:
                q = H.summarize([H.bundle(unseen[mode, i]) for i in range(2)])
                detail[condition + "-" + mode] = q
                print(
                    "length",
                    condition,
                    mode,
                    np.round(q["pair_all"]["length"]["frozen"]["to_calibrated"], 5),
                    flush=True,
                )
                if mode == "time":
                    before = json.load(open(ROOT / "hidden.json"))[condition + "-estimated"]
                    assert (
                        abs(
                            q["pair_all"]["length"]["calibrated"]["error"][0]
                            - before["pair_all"]["length"]["calibrated"]["error"][0]
                        )
                        < 0.00001
                    )
    (ROOT / f"relation_{group}.json").write_text(
        json.dumps(dict(camera=opts, objects=detail), indent=1) + "\n"
    )


def validate_mode(m, p, z, native, rho):
    book, ids, signal, a, beta = p
    k = K.MOMENT
    actual = m.learn(
        native[:, K.SNAP],
        rho[:, 129:993].reshape(24, len(k), 8, 4).prod(2),
        m.codes(book, ids[:, :-1]),
        signal[:, :108],
        a[:, :108],
        beta[:, :108],
    )
    gap = float((actual - z[:, K.FOLLOW]).abs().max())
    assert gap < 1.0e-4, gap
    if getattr(m, "link", False):
        v = book[0]
        t = z[0, 745]
        answer = lambda i, j: t @ (v[i] - v[j]) / np.sqrt(2)
        triangle = answer(179, 297) + answer(297, 467) + answer(467, 179)
        assert triangle.abs().max() < 0.0001 and answer(179, 179).abs().max() == 0


if __name__ == "__main__":
    for part in sys.argv[1:]:
        judge(part, part == "dev")
