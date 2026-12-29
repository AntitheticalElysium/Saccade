"""Revisit an entire world without resetting between updates. All comparisons are strictly after an observation."""

import sys, json, time
from pathlib import Path
import numpy as np
import torch
import walk_data as W
from walk_data import B, E, C, ARMS, ROOT, DECK, RUN, TIMES, RAY, CONDITIONS, SIGNALS, turn, addresses
from collections import defaultdict

STEPS = (8, 1, 32)


def study(g, condition):
    with np.load(RUN / f"{condition}-{g}.npz") as base:
        return {k: base[k] for k in ("cue", "pose", "s", "correct", "estimated")}


@torch.no_grad()
def verify(g=2):
    # Compare projected recurrence against literal writes into the last mixer for one continuous walk.
    data = study(g, "poor")
    net, *_ = B.network(2)
    body = net.belief
    m = body.mixers[-1]
    x = torch.from_numpy(np.load(DECK / f"x_{g}.npy", mmap_mode="r")[0].astype("float32"))[None]
    track = np.load(RUN / f"population{g}.npz")
    population = torch.from_numpy(track["projected"][:, 0:1])
    per = torch.from_numpy(track["factor"][0:1])
    results = []
    for index, arm in enumerate(ARMS):
        field = W.variant(arm)
        uv = field.basis()
        s = m.initial(1, "cpu")
        intended = population[index, :, 0]
        dif = []
        shift = []
        clean = m.initial(1, "cpu")
        rw = []
        for t in range(1000):
            if t >= TIMES[0]:
                a = t - TIMES[0]
                code = torch.from_numpy(data["cue"][0, data["s"][0, a]])[None]
                correction = torch.from_numpy(data["estimated"][index % 2, 0, a])[None]
                val = field.input(torch.cat([torch.zeros_like(correction), correction / 0.5], -1))
                left = update(field, code, intended, val)
                s = field.write(s, code, correction * 0, correction, uv)
                dif.append(float((field.population(s.ssm, uv) - left).abs().max()))
            else:
                left = intended
            part = x[:, 2 * t : 2 * (t + 1)]
            r, s = m(body.norms[-1](part), s)
            origin, clean = m(body.norms[-1](part), clean)
            v = body.final_norm(part + r)
            v0 = body.final_norm(part + origin)
            shift.append(float((v - v0).norm() / v0.norm()))
            intended = (
                population[index, :, t + 1] + (left - population[index, :, t]) * per[:, t, :, None, None]
            )
        assert max(dif) < 0.001, max(dif)
        results.append(
            dict(
                rule=arm[0],
                seed=arm[1],
                max_abs=max(dif),
                mean_relative_output_change=float(np.mean(shift)),
                max_relative_output_change=max(shift),
            )
        )
        print(results[-1], flush=True)
    (ROOT / "walk_check.json").write_text(json.dumps(results, indent=1) + "\n")


def update(field, code, body, value):
    x = value[:, None]
    if field.rule == "delta":
        x = x - code[:, None] @ body.mT
    return body + x.mT @ code[:, None]


@torch.no_grad()
def step(field, population, fade, cue, slots, signal, interval):
    # Projection of the existing recurrent state. Projecting and then updating is exact
    # for the fixed lower trajectory and the orthonormal bases used here.
    B, T, H, C, D = population.shape
    assigned = torch.from_numpy(slots)
    select = cue[torch.arange(B)[:, None, None], assigned]
    v = field.input(torch.cat([torch.zeros_like(signal), signal / 0.5], -1))
    selected = field.gain().view(H)
    latent = population.new_empty((B, T, C, D))
    reads = population[:, 0].clone()
    for t in range(T):
        latent[:, t] = torch.einsum("bhij,h->bij", reads, selected) * field.scale / field.level
        if t + 1 == T:
            break
        at = t - TIMES[0]
        if at >= 0 and at % interval == 0:
            reads = update(field, select[:, at], reads, v[:, at])
        reads = population[:, t + 1] + (reads - population[:, t]) * fade[:, t, :, None, None]
    return latent.numpy()


def project(centers, heights, view, cells):
    return addresses.project(np.c_[centers, heights], view, cells)


def measure(g, rows, truth, data, kind, interval, latent):
    pose, actual = data["pose"], truth["pose"]
    key = data["cue"]
    j, s, k, t, c = rows[rows[:, 0] == g, 1:].T
    local = RAY[k] * truth[kind][j, s, k, None]
    filed = pose[j, s, :2] + turn(pose[j, s, 2], local[:, :2])
    view = pose[j, t]
    v = np.einsum("abk,ak->ab", latent[j, t], key[j, s])
    good = project(filed, local[:, 2], view, c)
    changed = project(filed + v, local[:, 2], view, c)
    # Did any supporting update *strictly before* prediction directly concern this moment?
    candidates = data["s"][j, ::interval]
    dist = np.abs(candidates - s[:, None, None])
    dist[TIMES[None, ::interval] >= t[:, None]] = 2001
    closest = dist.min((1, 2))
    # Ideal signed shift into the *currently believed* frame. Never sent to learner.
    goal = turn(-actual[j, t, 2], actual[j, s, :2] - actual[j, t, :2])
    needed = turn(view[:, 2], goal) + view[:, :2] - pose[j, s, :2]
    norm = lambda x: np.linalg.norm(x, axis=-1)
    panel = dict(
        maze=g * 24 + j,
        t=t,
        s=s,
        old=good.astype(float),
        now=changed.astype(float),
        closest=closest,
        shift=norm(v),
        aim=norm(needed),
        after=norm(v - needed),
    )
    # Compare to what happens when we just ask about the two returned views, not a different ray.
    a = np.arange(0, len(TIMES), interval)
    orig = TIMES[a]
    keep = orig <= 992
    a = a[keep]
    orig = orig[keep]
    j = np.arange(len(pose))[:, None, None]
    best = data["s"][:, a]
    follow = orig + 8
    pred = np.einsum("btck,btsk->btsc", latent[:, follow], key[j, best])

    def error(u):
        return turn(-pose[:, follow][:, :, None, 2], pose[j, best, :2] + u - pose[:, follow][:, :, None, :2])

    reference = turn(-actual[:, follow][:, :, None, 2], actual[j, best, :2] - actual[:, follow][:, :, None, :2])
    initial = error(0.0)
    inferred = error(pred)
    sep = lambda xy: norm(xy[:, :, 0] - xy[:, :, 1])
    opportunity = dict(
        maze=24 * g + np.arange(len(pose)),
        raw=norm(initial - reference),
        after=norm(inferred - reference),
        gain=norm(initial - reference) - norm(inferred - reference),
        shift=norm(pred),
        separation=np.abs(sep(initial) - sep(reference)) - np.abs(sep(inferred) - sep(reference)),
    )
    return panel, opportunity


def report(results):
    collect = lambda items: {k: np.concatenate([q[k] for q in items]) for k in items[0]}
    panel, opportunity = [collect(seq) for seq in zip(*results)]
    ret = {}
    for key, x in opportunity.items():
        if key != "maze":
            ret[key] = E.interval(x, opportunity["maze"])
    d = panel["closest"]
    opportunities = ret
    counts = {}
    for name, sel in [
        ("all", np.ones_like(d, bool)),
        ("same", d == 0),
        ("near", (d > 0) & (d <= 16)),
        ("other", (d > 16) & (d < 2001)),
        ("unavailable", d == 2001),
    ]:
        k = int(sel.sum())
        if not k:
            continue
        maze = panel["maze"][sel]
        ratios = lambda y: E.interval(y[sel].astype(float), maze)
        counts[name] = dict(
            n=k,
            nworld=len(np.unique(maze)),
            before=ratios(panel["old"]),
            after=ratios(panel["now"]),
            net=ratios(panel["now"] - panel["old"]),
            rescued=int(((panel["now"] > panel["old"]) & sel).sum()),
            lost=int(((panel["now"] < panel["old"]) & sel).sum()),
            mean_shift=ratios(panel["shift"]),
            camera_gain=ratios(panel["aim"] - panel["after"]),
        )
    return dict(panel=counts, support=opportunities)


def lines(results):
    r = [[], []]
    for i in range(2):
        for a, b in zip(results[0], results[1]):
            r[i].append(
                {k: v if k in ("maze", "closest", "t", "s") else 0.5 * (v + b[i][k]) for k, v in a[i].items()}
            )
    return list(zip(*r))


@torch.no_grad()
def run():
    tic = time.monotonic()
    rows = W.old_queries()
    out = {}
    methods = [W.variant(a) for a in ARMS]
    for condition in CONDITIONS:
        acc = defaultdict(list)
        for g in E.DEV:
            p = E.sensor(g)
            data = study(g, condition)
            cue = torch.from_numpy(data["cue"])
            with np.load(RUN / f"population{g}.npz") as a:
                pop, fade = (torch.from_numpy(a[n]) for n in ("projected", "factor"))
            for i, (field, (variant, seed)) in enumerate(zip(methods, ARMS)):
                for k in SIGNALS:
                    for steps in STEPS:
                        if steps != 8 and condition != "poor":
                            continue
                        key = f"{variant}-{k}-{steps}"
                        cache = step(
                            field, pop[i], fade, cue, data["s"], torch.from_numpy(data[k][i % 2]), steps
                        )
                        acc[key, seed].append(measure(g, rows, p, data, k, steps, cache))
            print(condition, g, round(time.monotonic() - tic, 1), flush=True)
        reps = out[condition] = {}
        for key in sorted(set(k for k, v in acc)):
            pair = [acc[key, seed] for seed in E.SEEDS]
            reps[key] = report(lines(pair))
            for q in ["all", "same", "near", "other", "unavailable"]:
                if q in reps[key]["panel"]:
                    a = reps[key]["panel"][q]
                    # Count transitions for the first seed separately; changes of an averaged bit are ambiguous.
                    a.pop("rescued")
                    a.pop("lost")
            reps[key]["seeds"] = [
                dict(
                    net=report(x)["panel"]["all"]["net"][0],
                    gained=int(sum((a["now"] > a["old"]).sum() for a, b in x)),
                    lost=int(sum((a["now"] < a["old"]).sum() for a, b in x)),
                )
                for x in pair
            ]
            r = reps[key]
            print(
                key,
                "panel",
                round(r["panel"]["all"]["net"][0], 6),
                "support",
                round(r["support"]["gain"][0], 4),
                flush=True,
            )
    (ROOT / "walk.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        verify()
    else:
        run()
