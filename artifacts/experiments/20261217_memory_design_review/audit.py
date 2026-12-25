"""Summaries from the simulator tapes. No learned features and no model optimization."""

from pathlib import Path
import numpy as np
import json
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
EPS = [0.1, 0.25, 0.5, 1.0]
ACTIONS = {
    "drink": ("raw", "d", "water_drink", [1, 2, 3, 4]),
    "cow": ("food", "f", "cow_food", [1, 2, 3, 4, 6, 8]),
    "plant": ("food", "f", "plant_food", [1, 2, 4, 6, 8]),
}


def save(name, z):
    (OUT / (name + ".json")).write_text(
        json.dumps(z, allow_nan=False, indent=1, default=lambda a: a.tolist()) + "\n"
    )


def life(z):
    d = z["dead"].astype(int)
    return d.cumsum(0) - d


def infer(z, name):
    # Compare prediction using exact-clipping-compatible hypotheses. Event identity and numeric
    # values are privileged. An observer does not get these labels in training or play.
    pre, delta, key, values = ACTIONS[name]
    choices = np.array(values)
    x = z[name] & ~z["dead"]
    lives = life(z)
    tally = []
    per_world = []
    for b in range(x.shape[1]):
        prev = 0
        world = np.ones(len(choices), bool)
        own = world.copy()
        evidence = []
        rows = []
        for t in np.flatnonzero(x[:, b]):
            which_life = lives[t, b]
            if which_life != prev:
                prev = which_life
                own[:] = True
            y = z[delta][t, b]
            space = 9 - z[pre][t, b]
            pos = z["face"][t, b]
            v = np.minimum(space, choices)
            compatible = v == y
            assert compatible[choices == z["law_" + key][b]].all()

            def guess(h):
                return float(np.mean(compatible[h]))

            diff_site = [tt for ll, pp, tt in evidence if ll < which_life and (pp != pos).any()]
            relevant = len(np.unique(v[own])) > 1
            cross = bool(relevant and world.sum() == 1 and len(diff_site))
            rows.append(
                dict(
                    world=b,
                    episode=which_life,
                    age=t,
                    informative=np.ptp(v) > 0,
                    exact=compatible.sum() == 1,
                    prior_other=bool(diff_site),
                    strict=cross,
                    same=bool(relevant and world.sum() == 1 and not diff_site),
                    prior_help=(guess(world) > guess(own) + 1e-7),
                    world_probability=guess(world),
                    life_probability=guess(own),
                    bit_improvement=np.log2(guess(world) / guess(own)),
                    gap=int(t - max(diff_site)) if cross else 0,
                )
            )
            if compatible.sum() == 1:
                evidence.append((which_life, pos.copy(), t))
            world &= compatible
            own &= compatible
        tally.extend(rows)
        per_world.append(
            [
                len(rows),
                sum(q["exact"] for q in rows),
                sum(q["prior_help"] for q in rows),
                sum(q["strict"] for q in rows),
                sum(q["bit_improvement"] for q in rows),
            ]
        )
    a = np.array(per_world)
    wanted = [v for v in tally if v["strict"]]
    events = len(tally)
    return dict(
        episodes=int(x.shape[1]),
        events=events,
        worlds_with_event=int((a[:, 0] > 0).sum()),
        visible=int(a[:, 1].sum()),
        worlds_identified=int((a[:, 1] > 0).sum()),
        worlds_helped=int((a[:, 2] > 0).sum()),
        strict=len(wanted),
        strict_worlds=int((a[:, 3] > 0).sum()),
        helped=int(a[:, 2].sum()),
        bits=float(a[:, 4].sum()),
        strict_per_million=len(wanted) * 1e6 / x.size,
        delay=np.quantile([q["gap"] for q in wanted], [0.5, 0.9]).tolist() if wanted else None,
        over256=sum(q["gap"] > 256 for q in wanted),
        over1024=sum(q["gap"] > 1024 for q in wanted),
        world_at_risk_mean_p=float(np.mean([q["world_probability"] for q in wanted])) if wanted else None,
        life_at_risk_mean_p=float(np.mean([q["life_probability"] for q in wanted])) if wanted else None,
    ), a


def coverage(z):
    T, n = z["dead"].shape
    # Same rectangular screen coverage as the reviewed implementation. Count each new footprint cell once.
    life_after = z["dead"].cumsum(0)
    p = z["after"].astype(int)
    edges = np.stack(np.meshgrid(np.arange(-3, 4), np.arange(-4, 5), indexing="ij"), 2).reshape(-1, 2)
    ticks = np.full((n, 4096), -1, int)
    visits = ticks.copy()
    cols = ["first", "later", "later_no_jump"]
    totals = np.zeros((3, n, 5), int)
    for t in range(T):
        current = life_after[t]
        v = p[t, :, None, :] + edges
        legal = ((v >= 0) & (v < 64)).all(2)
        enter = (
            legal
            if t == 0
            else legal & (z["dead"][t, :, None] | (abs(v - p[t - 1, :, None, :]) > [3, 4]).any(2))
        )
        i, j = np.nonzero(enter)
        a = v[i, j] @ [64, 1]
        last = ticks[i, a]
        earlier = (visits[i, a] < current[i]) & (last >= 0)
        first = current[i] == 0
        live = ~first & ~z["dead"][t, i]
        lg = (last >= 0) & (t - last > 256)
        data = np.stack([np.ones(len(a)), last < 0, earlier, lg, lg & earlier], 1).astype(int)
        for b, s in enumerate((first, ~first, live)):
            np.add.at(totals[b], i[s], data[s])
        r, c = np.nonzero(legal)
        loc = v[r, c] @ [64, 1]
        ticks[r, loc] = t
        visits[r, loc] = current[r]
    return {
        key: dict(zip(["enter", "never", "prior_life", "long", "long_prior_life"], row.sum(0)))
        for key, row in zip(cols, totals)
    }, totals


def summary(z, ref):
    e = life(z)
    dead = z["dead"]
    n = dead.sum(0)
    x = z["restored"]
    assert (e[x] > 0).all()
    unique = np.unique((e + np.arange(e.shape[1])[None, :] * len(e))[x]).size
    take = e > 0
    endmask = take & dead
    total = n.sum()
    step = np.cumsum(dead, axis=0) > 0
    arms = dict(
        episodes=len(n),
        steps=dead.size,
        lives=n.sum() + len(n),
        lives_per_world=1 + n.mean(),
        first_frames_after=int((~step).sum()),
        first_mean_capped=(e == 0).sum() / len(n),
        later_mean_censored=take.sum() / total,
        prior_reactivations=x.sum(),
        zombie_reactivations=z["zombie"].sum(),
        lives_with_reactivation=unique,
        reactivation_share=unique / total,
        spawn_offset=z["offset"].sum(),
        death_achievements=float(z["ach"][endmask].mean()) if endmask.any() else None,
        reached_tree=(z["tree"] & take).sum(),
        p_earlier_deaths=(dead & (e == 0)).sum(),
        restored_in_1st10=0,
    )
    starts = np.where(dead, np.arange(len(e))[:, None] + 1, 0)
    arms["restored_in_1st10"] = int(
        (x & (np.arange(len(e))[:, None] - np.maximum.accumulate(starts, 0) < 10)).sum()
    )
    if ref is not None:
        arms["coverage"], ref["enter"] = coverage(z)
    return arms


def stats(a, b):
    v = np.asarray(a, float) - np.asarray(b, float)
    samples = np.random.default_rng(2381).integers(len(v), size=(4000, len(v)))
    return dict(diff=float(v.mean()), ci95=np.percentile(v[samples].mean(1), [2.5, 97.5]))


def run(partial):
    data = {}
    pairs = {}
    raw = {}
    for i, eps in enumerate(EPS):
        q = {}
        for b in (0, 1):
            for mode in ["mask", "fresh", "spawn"]:
                label = f"{eps}_{b}_{mode}"
                key = ("origin" if mode == "spawn" else "sim") + f"_{i}_{b}_{int(mode != 'mask')}"
                path = OUT / (key + ".npz")
                if partial and not path.exists():
                    continue
                z = dict(np.load(path))
                hold = {}
                body = summary(z, hold if mode == "spawn" else None)
                if b:
                    for kind in ACTIONS:
                        body[kind], hold[kind] = infer(z, kind)
                if mode == "mask":
                    q[b] = z["dead"]
                if mode == "fresh":
                    assert np.array_equal((life(z) == 0), q[b].cumsum(0) - q[b] == 0)
                    pairs[label + "_vs_mask"] = stats(z["dead"].sum(0), q[b].sum(0))
                if b == 1 and mode == "spawn":
                    pairs[label + "_vs_standard"] = stats(z["dead"].sum(0), raw[f"{eps}_0_spawn_deaths"])
                data[label] = body
                raw[label + "_deaths"] = z["dead"].sum(0)
                raw.update({label + "_" + k: v for k, v in hold.items()})
                print(
                    label,
                    round(body["lives_per_world"], 3),
                    int(body["prior_reactivations"]),
                    int(body["spawn_offset"]),
                    [body[k]["strict"] for k in ACTIONS if k in body],
                )
    if not partial:
        save("joint", dict(results=data, comparisons=pairs))
        np.savez_compressed(ROOT / "counts.npz", **raw)


if __name__ == "__main__":
    run("--partial" in sys.argv)
