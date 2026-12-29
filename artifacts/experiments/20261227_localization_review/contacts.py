"""Check the recorded first-contact judge, overall reliability, legal prompt and action controls."""

from pathlib import Path
import numpy as np
import json

H = Path(__file__).resolve().parent
R = Path.home() / ".cache/saccade_runs"
J = R / "20261223_maze_judge"
P = R / "20261225_grown_together"
A = H.parents[1] / "saccade_ap1_maze/p1_world1"
F = np.load(J / "panel/dev.npz")
D = {k[6:]: F[k] for k in F.files if k.startswith("count_")}
W = len(F["mazes"])
draw = np.random.default_rng(2916).integers(0, W, size=(6000, W))
i, t, act, g, n, tr = [D[k] for k in ("maze", "t", "action", "prompt", "objects", "touched")]


def ci(v, x):
    idx = np.unique(x)
    d = np.random.default_rng(1).choice(idx, size=(5000, len(idx)))
    s = np.bincount(x, weights=v)
    c = np.bincount(x)
    return [v.mean(), *np.quantile(s[d].sum(-1) / c[d].sum(-1), [0.025, 0.975])]


def pred(role, k, branch=0):
    suffix = "-today" if role == "old" else ""
    q = np.load(P / f"maze-{k:02d}-rewards{suffix}.npz")
    z = q["rows"].astype(float)
    cost = z[:, 4 + 2 * branch]
    prob = np.where(z[:, 2] > 0, np.exp(cost), -np.expm1(cost))
    a = np.full((96, 1000), np.nan)
    m = z[:, 0].astype(int)
    s = z[:, 1].astype(int) - 1
    a[m, s] = prob
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(z[:, 2], reward[m, s])
    return a, -cost.mean()


def analysis():
    global reward

    def record(nm):
        out = []
        for z, (batch, slot) in enumerate(F["mazes"]):
            with np.load(J / "raw" / f"raw-{batch:05d}.npz") as a:
                out.append(a[f"{slot}_{nm}"])
        return np.stack(out).astype(int)

    reward = record("reward")
    actions = record("action")
    touch = record("touched")
    goal = record("goal")[:, :1000]
    assert np.all(g == goal[i, t])
    before = np.c_[np.zeros(96, int), touch[:, :-1]]
    new = touch & ~before
    on = (tr >= 0) & ((before[i, t] >> tr.clip(min=0)) & 1 == 0)
    observed = actions[i, t] == act
    missed = (tr < 0) & observed
    ok = on & observed
    want = tr == g
    assert ok.sum() == 1218 and want[ok].sum() == 841
    assert len(set(zip(i[ok], t[ok]))) == ok.sum()
    np.testing.assert_array_equal(reward[i[ok], t[ok]], want[ok])
    idx = i[ok]
    time = t[ok]
    yes = want[ok]
    spans = np.array([np.max(n[i == m]) for m in range(W)])
    wrong = (reward > 0) & ~((new >> goal & 1) > 0)
    out = dict(
        claimed=int(ok.sum()),
        unique=int(len(set(zip(i[ok], t[ok])))),
        actual_reward=int(reward.sum()),
        fresh=int((new != 0).sum()),
        unexplained=np.argwhere(wrong),
        sizes=spans,
        archive={},
    )
    for age in [1, 10]:
        data = np.load(A / f"readings_{age:02d}/answers_dev.npz")
        score = data["count"].astype(float)
        yes_score = score[np.arange(len(score)), np.maximum(tr, 0)]
        other = (np.arange(6)[None, :] < n[:, None]) & (np.arange(6)[None, :] != tr[:, None])
        no_score = np.where(other, score, 0).sum(1) / np.maximum(1, other.sum(1))
        actual = score[np.arange(len(score)), g]
        norm = dict(
            requested=ci(actual[ok & want], i[ok & want]),
            other=ci(actual[ok & ~want], i[ok & ~want]),
            forced_yes_all=ci(yes_score[on], i[on]),
            forced_no_all=ci(no_score[on], i[on]),
            first_gap=ci((yes_score - no_score)[on], i[on]),
            actual_wrong_switch=ci((yes_score - actual)[ok & ~want], i[ok & ~want]),
            near_empty=ci(actual[tr < 0], i[tr < 0]),
            near_empty_actual=ci(actual[missed], i[missed]),
            recorded_touch=int(ok.sum()),
            other_command_fresh=int((on & ~observed).sum()),
        )
        out["archive"][age] = norm
        print(age, "December, official", norm["requested"], norm["other"], "fresh gap", norm["first_gap"])
    exp = json.loads((H / "exposure.json").read_text())
    scores = {}
    for age in (1, 2, 4):
        for key, role, kind in ([("old", "old", 0)] if age in [1, 2] else []) + [
            ("pilot", "pilot", 0),
            ("none", "pilot", 2),
        ]:
            a, loss = pred(role, age, kind)
            label = f"{key}_{age}"
            scores[label] = a
            row = out[label] = dict(mean=loss, fresh_comp={})
            u = a[idx, time]
            for tag, h in [("all", np.ones(W, bool)), ("small", spans == 3), ("large", spans == 6)]:
                mask = h[idx]
                m = idx[mask]
                p = u[mask]
                y = yes[mask]
                stats = row["fresh_comp"][tag] = dict(
                    n=len(m),
                    paid=int(y.sum()),
                    goal=ci(p[y], m[y]),
                    other=ci(p[~y], m[~y]),
                    goal_under_50=int((p[y] < 0.5).sum()),
                    false_over_50=int((p[~y] > 0.5).sum()),
                )
                stats["mass"] = float(a[h].mean())
                stats["base_rate"] = float(reward[h].mean())
                stats["missed_all"] = int(np.sum((a[h] < 0.5) & (reward[h] == 1)))
                stats["false_all"] = int(np.sum((a[h] > 0.5) & (reward[h] == 0)))
                if tag != "all":
                    s = exp[str(2500 * age)][tag]

                    def prior(q):
                        return np.log(s[q] / (s["fresh"] - s[q]))

                    inc = prior("recorded") - prior("redrawn")
                    lift = np.exp(inc)
                    counter = p * lift / (1.0 - p + lift * p)
                    stats["if_only_prior"] = ci(counter[y], m[y])
                    stats["false_if_only_prior"] = ci(counter[~y], m[~y])
            print(
                label,
                *[
                    (
                        g,
                        round(v["goal"][0], 4),
                        round(v["other"][0], 5),
                        v["paid"],
                        v["n"] - v["paid"],
                        v["false_all"],
                    )
                    for g, v in row["fresh_comp"].items()
                ],
            )
        if age in (1, 2):
            body = scores[f"pilot_{age}"] - scores[f"old_{age}"]
            out[f"difference_{age}"] = {
                k: ci(body[i[mask], t[mask]], i[mask])
                for k, mask in [("positive", ok & want), ("other", ok & ~want)]
            }
    # Deliberately bad forecaster around contact: it pays exactly when it
    # is asked to, and confidently pays everywhere else. No claim this runs in an agent.
    pass_bad = np.where(new, reward, 1)
    out["stress"] = dict(
        on_target=float(pass_bad[idx[yes], time[yes]].mean()),
        on_other=float(pass_bad[idx[~yes], time[~yes]].mean()),
        false_rewards=int(np.sum((pass_bad == 1) & (reward == 0))),
        examples=int(reward.size),
    )
    print("uncounted", out["unexplained"], out["stress"])
    (H / "contacts.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda z: z.tolist()) + "\n"
    )


if __name__ == "__main__":
    analysis()
