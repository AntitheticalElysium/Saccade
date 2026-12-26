"""Inventory, pairing and label semantics. CPU, numpy only, stream archives, no simulator side effects."""

import json
from pathlib import Path
import numpy as np
import inspect, ast
from design import SOURCE

D = Path(__file__).resolve().parent
P = D.parent
R = D / "run"
CA = Path.home() / ".cache/saccade_runs"
F = CA / "20261225_free_questions"
T = CA / "20261224_maze_teacher/labels"
M = CA / "20261223_maze_judge/raw"
G = CA / "20261225_grown_together"
np.seterr(invalid="raise", divide="raise")


def dump(name, obj):
    (D / name).write_text(json.dumps(obj, indent=1, default=lambda z: z.tolist(), allow_nan=False) + "\n")


def rate(a, b):
    return dict(n=int(b.sum()), num=int((a & b).sum()), frac=float(a[b].mean()) if b.any() else None)


def ugroup(r):
    a = r["action"]
    p = r["prev"]
    rew = r["reward"]
    sleep = r["sleep"]
    return {
        k: rate(a != p, x)
        for k, x in [
            ("all", p >= 0),
            ("awake", (p >= 0) & ~sleep),
            ("nonzero", (p >= 0) & (rew != 0)),
            ("positive", (p >= 0) & (rew > 0)),
            ("negative", (p >= 0) & (rew < 0)),
            ("earned", (p >= 0) & (rew >= 0.9)),
            ("end", (p >= 0) & r["death"]),
            ("nonzero_or_initial", rew != 0),
        ]
    }


def cq():
    arrays = []
    out = {}
    for g in range(89, 95):
        with np.load(SOURCE / f"batch-{g:06d}.npz") as read:
            z = {
                k: read[k]
                for k in [
                    "t_action",
                    "t_reward",
                    "t_terminated",
                    "t_exogenous",
                    "s_sleep",
                    "s_light",
                    "s_body",
                    "s_ach",
                    "ep_world",
                    "ep_life",
                    "ep_T",
                    "ep_eps",
                    "ep_laws",
                ]
            }
        needs = dict(np.load(G / f"needs-{g}.npz"))
        for j in range(24):
            i = (g - 89) * 24 + j
            isworld = z["ep_world"] == 2136 + i
            lens = z["ep_T"][isworld]
            start = np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
            steps = np.arange(2520)
            at = steps - start
            life = np.repeat(np.arange(len(lens)), lens)
            assert np.all(z["ep_life"][isworld] == np.arange(len(lens))) and len(start) == 2520
            t = j * 2520 + steps
            s = t + life + np.flatnonzero(isworld)[0]
            cmd = z["t_action"][t]
            prev = np.where(at > 0, np.roll(cmd, 1), -1)
            y = z["t_reward"][t]
            b = z["s_body"][s, 0]
            dh = z["s_body"][s + 1, 0] - b
            ach = (z["s_ach"][s + 1].astype(int) - z["s_ach"][s]).sum(1)
            np.testing.assert_allclose(y, 0.1 * dh + ach, atol=2e-5)
            full, short, kl = (needs[f"{j}_{k}"] for k in ("full", "short", "kl"))
            arrays.append(
                dict(
                    action=cmd,
                    prev=prev,
                    life=life.astype(np.int16),
                    step=at.astype(np.int16),
                    clock=(steps + life).astype(np.int16),
                    sleep=z["s_sleep"][s],
                    new_ach=ach.astype(np.int8),
                    health=b.astype(np.int8),
                    dhealth=dh.astype(np.int8),
                    light=z["s_light"][s],
                    death=z["t_terminated"][t],
                    reward=y,
                    exogenous=z["t_exogenous"][t],
                    eps=z["ep_eps"][isworld][0],
                    full=full,
                    short=short,
                    kl=kl,
                )
            )
    info = {k: np.stack([x[k] for x in arrays]) for k in arrays[0]}
    out["stored_prev_vs_executed"] = ugroup(info)
    starts = info["step"] == 0
    out["first_action_row"] = rate(starts, info["reward"] != 0)
    ok = info["short"] < 255
    need = ok & (info["full"] != info["short"])
    out["expert_disagrees"] = rate(need, ok)
    out["expert_disagrees_awake"] = rate(need, ok & ~info["sleep"])
    out["sleeps_when_needed"] = rate(info["sleep"], need)
    out["sleeps_teaching_nonrandom"] = rate(info["sleep"], ~info["exogenous"])
    np.savez_compressed(D / "craftax_metadata.npz", **info)
    dump("craftax_rows.json", out)
    print("Craftax", out, flush=True)


def get_asked():
    # exactly the goal process used in the pilot, under a local RNG, with no trainer import
    tree = ast.parse((P / "20261225_grown_together/watch.py").read_text())
    node = next(x for x in tree.body if type(x) == ast.FunctionDef and x.name == "asked")
    ns = {"np": np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<asked>", "exec"), ns)
    return ns["asked"]


def maze():
    schools = {"train": range(10, 130), "monitor": range(2), "dev": range(2, 6), "probe": range(132, 142)}
    details = {}
    rows = []
    asked = get_asked()
    val = np.arange(1000)
    for split, groups in schools.items():
        for g in groups:
            lab = T / f"label-20261223_maze_judge-{g:05d}.npz"
            with np.load(lab) as labels, np.load(M / f"raw-{g:05d}.npz") as raw:
                assert len(labels.files) == 72
                z0 = np.load(F / f"any/labels-{g:05d}.npz") if split == "probe" else None
                for j in range(24):

                    def r(k):
                        return raw[f"{j}_{k}"]

                    size = int(r("size"))
                    n = 3 if size == 9 else 6
                    own, taught, known = (labels[f"{j}_{name}"] for name in ["teach", "taught", "noticed"])
                    show = r("shown_pixels")[:1000].astype(int)
                    assert own.shape == taught.shape == known.shape == (1000, n)
                    assert np.all(known == np.maximum.accumulate(show >= 25, axis=0))
                    visible = show > 0
                    valid = taught.astype(bool)
                    goal = r("goal")[:1000].astype(int)
                    cmd = r("action").astype(int)
                    rew = r("reward")
                    clash = cmd[1:] != cmd[:-1]
                    m = details.setdefault(split + str(size), {})
                    for k, num in dict(
                        games=1,
                        opportunities=valid.size,
                        labels=int(valid.sum()),
                        hidden25=(valid & (known > 0) & (show < 25)).sum(),
                        hidden0=(valid & (known > 0) & ~visible).sum(),
                        goaldiff=((own.max(1) != own.min(1)) & valid.all(1)).sum(),
                        goalsall=valid.all(1).sum(),
                        matches=(own[val, goal] == cmd).sum(),
                        actions=len(goal),
                        cmd_change=clash.sum(),
                        cmd_pairs=clash.size,
                        reward_offset=(clash & (rew[1:] != 0)).sum(),
                        rewards=(rew[1:] != 0).sum(),
                    ).items():
                        m[k] = m.get(k, 0) + int(num)
                    if z0 is not None and n == 6:
                        i = len(rows)
                        # exam.lived creates one stream under this draw.
                        dice = np.random.default_rng([i, 1])
                        redraw, earned = asked(r("touched"), 6, dice.integers(6), dice)
                        old = z0[f"{j}_any"].astype(int)
                        teach = np.where(valid, own, 6)
                        assert np.array_equal(z0[f"{j}_seen"], known)
                        chosen = redraw[:1000].astype(int)
                        front = lambda y: y[val, chosen]
                        full, thing, wall = map(front, np.split(old, 3, axis=1))
                        prevt = np.maximum.accumulate(np.where(visible, val[:, None], -20000), axis=0)
                        prev25 = np.maximum.accumulate(np.where(show >= 25, val[:, None], -20000), axis=0)
                        last = np.maximum.accumulate(np.where(earned[:1000] > 0, val, 0))
                        rows.append(
                            dict(
                                g=g,
                                j=j,
                                seed=int(r("seed")),
                                goal=chosen,
                                orig=goal,
                                teacher=front(teach),
                                known=front(known).astype(bool),
                                area=front(show),
                                old=full,
                                thing=thing,
                                wall=wall,
                                age=val - front(prevt),
                                since25=val - front(prev25),
                                elapsed=val - last,
                                action=cmd,
                                prev=np.r_[-1, cmd[:-1]],
                                reward=earned[1:],
                                switch=(earned[:1000] > 0),
                                n_diff=(old[:, :6] != teach).sum(),
                                y_ever=np.maximum.accumulate(
                                    np.where(
                                        earned[:1000, None] > 0, np.eye(6, dtype=int)[np.r_[0, chosen[:-1]]], 0
                                    ),
                                    0,
                                )[val, chosen],
                            )
                        )
                if z0 is not None:
                    z0.close()
            if g % 25 == 0:
                print("census", g, flush=True)
    print("total", sum(a["opportunities"] for a in details.values()), flush=True)
    x = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    np.savez_compressed(D / "maze_metadata.npz", **x)
    # Which of the labels used to judge are the ones that motor learned?
    known = x["known"]
    valid = (x["old"] < 6) & (x["teacher"] < 6)
    same = x["old"] == x["teacher"]
    details["audit"] = {
        "all": rate(~same, valid),
        "known": rate(~same, valid & known),
        "search": rate(~same, valid & ~known),
        "any": int(x["n_diff"].sum()),
        "any_total": int(120 * 6000),
    }
    print(details["audit"])
    dump("maze_rows.json", details)


if __name__ == "__main__":
    cq()
    maze()
