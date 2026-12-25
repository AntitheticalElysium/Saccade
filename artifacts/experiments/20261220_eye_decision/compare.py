"""Condition on the same AP1 history. Integrate every feasible gaze and all 17 one-step motor alternatives."""

import numpy as np
from pathlib import Path
import json, sys
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
V = ROOT.parent / "20261217_active_recollection"
OLD = V / "run"
SEEDS = range(9217, 9220)


def get(k):
    return np.load(OLD / f"cached_dev/{k}.npy").astype(float)


ep, t, role, visit, expert, act, done, changed, dark, L = np.load(OLD / "sites_dev.npz")["rows"].T
n = len(t)
ordinary = role & 1 != 0
demo = expert > 0
returning = role & 16 != 0
ended = done > 0
event = (changed > 0) & ~ended
assert n == 4579 and (np.bincount(ep[ordinary]) == 1).all()
game = np.load(OLD / "action.npz")
assert np.array_equal(game["index"], np.arange(n))
logp = get("prob")
p = np.exp(logp)
np.testing.assert_allclose(p.sum(2), 1, atol=2e-6)
p /= p.sum(2, keepdims=True)
motor = get("motor")
np.testing.assert_allclose(motor, logp[np.arange(n), :, act], atol=1e-6)
judge = get("judge")
top = get("chosen")
assert (p.argmax(-1) == top).all()
actual = game["y"].mean(-1, dtype=float)
assert game["y"].shape == (n, 17, 16)
pay = np.einsum("nwi,ni->nw", p, actual)
q = get("published")
q /= q.sum(1, keepdims=True)
unif = np.full_like(q, 1 / 49)
reward = get("outcome")
cont = get("continuation")
joint = get("multi")[:, :, 0]
np.testing.assert_allclose(joint, reward + cont, atol=2e-6)
visual = get("visual")
second = get("second")
blur = get("blur_motor")
blur_joint = get("blur_outcome") + get("blur_continuation")
kind = np.arange(49)
centres = np.column_stack([kind // 7 + 1, kind % 7 + 1])
disjoint = (np.abs(centres[None] - centres[:, None]) >= 3).any(2)
other = disjoint / disjoint.sum(1, keepdims=True)
labels = np.load(ROOT.parents[1] / "eda/s0/s0_dev_labels.npz")
offset = np.r_[0, np.cumsum(labels["ep_T"].astype(int))[:-1]][ep] + t
assert np.array_equal(labels["t_action"][offset], act)
assert np.array_equal(~labels["t_exogenous"][offset].astype(bool), demo)
assert np.array_equal(labels["t_terminated"][offset], ended)
grid = np.zeros((n, 63), int)
idx = offset + ep
for j, tag in enumerate(["zombies", "cows", "skeletons", "arrows"], 1):
    delta = labels["s_" + tag + "_p"][idx].astype(int) - labels["s_pos"][idx, None].astype(int)
    ok = labels["s_" + tag + "_m"][idx] & (np.abs(delta) <= [3, 4]).all(2)
    ii, kk = np.where(ok)
    u, v = delta[ii, kk].T
    grid[ii, 31 + u * 9 + v] = j
grid[:, 31] = 0
cover = (np.abs(centres[:, None] - np.column_stack([np.arange(63) // 9, np.arange(63) % 9])[None]) <= 1).all(
    2
)


def covers(k):
    return ((grid == k).astype("f") @ cover.T) > 0


zombie = covers(1)
skeleton = covers(3)
metrics = dict(
    visual=((visual + second) / 2, ordinary),
    visual_a=(visual, ordinary),
    visual_b=(second, ordinary),
    visual_return=((visual + second) / 2, returning),
    changed=(reward, event),
    reward=(reward, (changed == 0) & ~ended),
    continued=(cont, ~ended),
    death=(cont, ended),
    joint=(joint, ordinary),
    expert=(motor, ordinary & demo),
    expert_all=(motor, demo),
    judge=(judge, ordinary & demo),
    judge_all=(judge, demo),
    modal_match=(top == act[:, None], ordinary & demo),
    pay=(pay, ordinary),
    pay_all=(pay, np.ones(n, bool)),
    zombie=(zombie, zombie.any(1)),
    skeleton=(skeleton, skeleton.any(1)),
    acuity=(motor - blur, ordinary & demo),
    acuity_all=(motor - blur, demo),
    outcome_acuity=(joint - blur_joint, ordinary),
    allocation_disjoint=(motor - motor @ other.T, ordinary & demo),
)
cache = {}


def grouped(mask, values):
    worlds, g = np.unique(ep[mask], return_inverse=True)
    counts = np.bincount(g)
    if len(worlds) not in cache:
        rows = len(worlds)
        # Deterministic bootstrap shared within an episode panel, in small chunks.
        cache[rows] = (
            np.random.default_rng(352109).multinomial(rows, np.ones(rows) / rows, 10000).astype(np.uint16)
        )
    totals = np.zeros((len(worlds), values.shape[1]))
    np.add.at(totals, g, values[mask])
    assert np.isfinite(totals).all()
    both = np.c_[totals, counts]
    sample = np.concatenate([block.astype(float) @ both for block in np.array_split(cache[len(worlds)], 20)])
    dist = sample[:, :-1] / sample[:, [-1]]
    return np.vstack([totals.sum(0) / counts.sum(), np.quantile(dist, [0.025, 0.975], axis=0)]).T


def effects(probs, pairs, tag):
    res = {a + "_vs_" + b: {} for a, b in pairs}
    saving = {}
    for m, (score, mask) in metrics.items():
        base = {k: np.einsum("snw,nw->sn", w, score, dtype=float) for k, w in probs.items()}
        cmp = [base[a] - base[b] for a, b in pairs]
        mean = np.column_stack([v.mean(0) for v in cmp])
        out = grouped(mask, mean)
        for (a, b), x, u in zip(pairs, cmp, out):
            k = a + "_vs_" + b
            res[k][m] = dict(
                delta=u.tolist(),
                fits=x[:, mask].mean(1).tolist(),
                sites=int(mask.sum()),
                games=int(len(np.unique(ep[mask]))),
            )
        saving[m] = mean.astype("f")
        saving[m + "_mask"] = mask
    np.savez_compressed(ROOT / (tag + ".npz"), episode=ep, pairs=np.array(list(res)), **saving)
    write(tag, res)
    return res


def write(k, z):
    (ROOT / (k + ".json")).write_text(json.dumps(z, indent=1, allow_nan=False) + "\n")


def basic():
    # Sharp crop alternatives in a fixed state. Hindsight can choose its crop after outcomes, independently per state.
    index = np.arange(n)
    pay_even = pay.mean(1)
    payoff_uniform = p.mean(1)
    marginal_tv = 0.5 * np.abs(p - payoff_uniform[:, None]).sum(-1).mean(1)
    # X denotes a uniform look before the body issues an action. I(X;A | scene), in nats.
    info = (p * (np.log(p.clip(min=1e-35)) - np.log(payoff_uniform[:, None].clip(min=1e-35)))).sum(-1).mean(1)
    chosen_counts = np.eye(17)[top.astype(int)].mean(1)
    flip = 1 - np.square(chosen_counts).sum(1)

    def expected(x):
        return np.sum(q * x, axis=1)

    def allocation(x):
        return expected(x) - x.mean(1)

    def aligned(x, y):
        a = x - x.mean(1, keepdims=True)
        b = y - y.mean(1, keepdims=True)
        return np.sum(a * b, axis=1) / np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1)).clip(min=1e-20)

    measures = dict(
        crop_changes_mode=np.ptp(top, 1) > 0,
        expected_modal_flip=flip,
        action_tv=marginal_tv,
        action_information=info,
        published_vs_uniform_action_tv=0.5 * np.abs(np.einsum("nw,nwi->ni", q - unif, p)).sum(1),
        reward_range=np.ptp(actual, 1) > 0.01,
        uniform_payoff=pay_even,
        payoff_gain=allocation(pay),
        payoff_ceiling=pay.max(1) - pay_even,
        expert_gain=allocation(motor),
        other_judge_gain=allocation(judge),
        expert_acuity=expected(motor - blur),
        uniform_acuity=(motor - blur).mean(1),
        expert_disjoint=expected(motor - motor @ other.T),
        preference_cross_judge=aligned(motor, judge),
        preference_outcome=aligned(motor, joint),
        preference_visual=aligned(motor, (visual + second) / 2),
        preference_pay=aligned(motor, pay),
        hindsight_imitation_gain=motor.max(1) - motor.mean(1),
        hindsight_other_judge=judge[index, motor.argmax(1)] - judge.mean(1),
        hindsight_imitation_pay=pay[index, motor.argmax(1)] - pay_even,
    )
    out = {}
    for name, mask in [
        ("ordinary", ordinary),
        ("ordinary_demo", ordinary & demo),
        ("all_demo", demo),
        ("ordinary_random", ordinary & ~demo),
        ("pays", ordinary & (np.ptp(actual, 1) > 0.01)),
        ("all", ep >= 0),
    ]:
        stamp = dict(sites=int(mask.sum()), games=int(len(np.unique(ep[mask]))))
        out[name] = {
            **stamp,
            **dict(zip(measures, grouped(mask, np.column_stack(list(measures.values()))).tolist())),
        }
    write("coupling", out)
    np.savez_compressed(ROOT / "coupling.npz", ep=ep, ordinary=ordinary, expert=demo, **measures)


def odds(raw):
    return softmax(raw / 0.125, axis=2)


def train_arms():
    models = {"uniform": unif[None], "published": q[None]}
    pairs = [("published", "uniform")]
    archive = {}
    for site in ["current", "history", "full"]:
        raw = []
        without = []
        for seed in SEEDS:
            z = np.load(ROOT / f"run/{site}{seed}.npz")
            here = z["order"], z["crops"]
            assert len(np.unique(here[0])) == 8176 and np.all(np.diff(np.sort(here[1], axis=-1), axis=-1) > 0)
            if site == "current":
                archive[seed] = here
            else:
                assert all(np.array_equal(u, v) for u, v in zip(here, archive[seed]))
            raw.append(z[site])
            if site == "full":
                without.append(z["history"])
        x = np.stack(raw).astype(float)
        models[site] = odds(x.sum(-1))
        pairs.extend([(site, "uniform"), (site, "published")])
        for j, tag in enumerate(["outcome", "visual"]):
            a = site + "_" + tag
            models[a] = odds(2 * x[:, :, :, j])
            pairs.append((site, a))
        if site == "full":
            models["withdraw"] = odds(np.stack(without).astype(float).sum(-1))
            pairs.append(("full", "withdraw"))
    pairs += [("full", "current"), ("full", "history"), ("history", "current")]
    stats = effects(models, pairs, "refits")
    for tag in (
        "published_vs_uniform",
        "full_vs_current",
        "full_vs_history",
        "full_vs_withdraw",
        "history_vs_current",
        "current_vs_published",
    ):
        print(
            tag,
            {
                k: round(v["delta"][0], 6)
                for k, v in stats[tag].items()
                if k in ["changed", "death", "visual", "pay", "judge", "expert"]
            },
            flush=True,
        )


def action():
    basic()
    arms = {"uniform": unif[None], "published": q[None]}
    pairs = [("published", "uniform")]
    for name in ("current", "integrated"):
        pred = np.load(OLD / f"logits_{name}.npz")["factual"].astype(float).sum(-1)
        shared = np.load(OLD / f"logits_act_{name}.npz")["factual"].astype(float)
        action = shared[:, :, :, 2]
        base0 = shared[:, :, :, :2].sum(-1)
        # Explicitly separate learning a third target from adding its forecast at choice.
        for design, baseline in [("solo", pred), ("shared", base0)]:
            suffix = name + "_" + design
            arms[suffix] = odds(baseline)
            for alpha, key in [(1 / 16, "sixteenth"), (0.25, "quarter"), (1.0, "equal")]:
                z = (baseline + 2 * alpha * action) / (1 + alpha)
                tag = suffix + "_" + key
                arms[tag] = odds(z)
                pairs.append((tag, suffix))
        pairs.extend([(name + "_shared", name + "_solo"), (name + "_shared_equal", name + "_solo")])
    old = json.loads((V / "eye_contrasts.json").read_text())
    stats = effects(arms, pairs, "motor")
    checks = {}
    for a, b in [
        ("published_vs_uniform", "published_vs_uniform"),
        ("integrated_shared_equal_vs_integrated_solo", "act_integrated_vs_integrated"),
    ]:
        for k, m in [
            ("pay", "payoff"),
            ("judge", "judge"),
            ("expert", "motor"),
            ("death", "terminal"),
            ("changed", "changed_reward"),
            ("visual", "visual"),
            ("zombie", "zombies"),
        ]:
            d = stats[a][k]["delta"][0] - old[b][m]["difference"]
            checks[a + "_" + k] = d
    write("parity", checks)
    print("Max mismatch", max(map(abs, checks.values())), flush=True)
    assert max(map(abs, checks.values())) < 2e-6


if __name__ == "__main__":
    if sys.argv[1] == "action":
        action()
    else:
        train_arms()
