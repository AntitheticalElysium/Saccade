"""Estimate what an intention tells a window scorer on unseen games.

Train only a readout. Compare its choices with the actual posterior
outcomes under every location. Reporting the same choices on lower
resolution controls separates the choice of address from sharp acuity.
"""

from pathlib import Path
import sys, json
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import log_softmax, softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261226_motor_and_eye"))
from compare_eyes import Rank
from paired import estimate

SEEDS = (33, 103, 919)
ARMS = ("image", "belief", "intent")
TEMP = 0.125


def fetch(tag, mode, n):
    rows = []
    models = set()
    keys = []
    for i in range(n):
        path = HERE / "run" / tag / ("looks_" + mode) / f"{i:04d}.npz"
        with np.load(path) as z:
            records = dict(z)
        keys.append(str(records.pop("uid")))
        models.add(str(records.pop("model")))
        rows.append(dict(**records, episode=np.full(len(records["t"]), i)))
    assert len(models) == 1 and len(set(keys)) == len(keys)
    data = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in data.values())
    logit = data["logits"].astype(float)
    assert logit.shape[1:] == (2, 49, 17)
    data["target"] = np.take_along_axis(log_softmax(logit, -1), data["label"][:, None, None, None], -1)[..., 0]
    data["accuracy"] = logit.argmax(-1) == data["label"][:, None, None]
    np.testing.assert_allclose(data["predictive"].sum(1), 1.0, atol=1e-5)
    return data, set(keys), models.pop()


def normal(x, axis):
    x = torch.as_tensor(x, dtype=torch.float)
    return x.mean(axis), x.std(axis, unbiased=False).clamp_min(0.001)


def features(x, a):
    return (torch.as_tensor(x, dtype=torch.float32) - a[0]) / a[1]


def channel(data, name, params):
    n = len(data["t"])
    if name == "image":
        return torch.zeros(n, 1, 512)
    return F.pad(features(data[name], params[name]), (0, 256))[:, None]


def fit(data, arm, seed, params, x, y, epochs=24):
    torch.manual_seed(seed)
    score = Rank(1)
    optimizer = torch.optim.AdamW(score.parameters(), lr=0.001, weight_decay=0.01)
    message = channel(data, arm, params)
    rng = torch.Generator().manual_seed(seed + 17)
    for i in range(epochs):
        for p in optimizer.param_groups:
            p["lr"] = 0.001 * (0.55 + 0.45 * np.cos(np.pi * i / epochs))
        for j in torch.randperm(len(x), generator=rng).split(64):
            pred = score(x[j], message[j])[:, 0, :, 0]
            penalty = pred - pred.mean(1, keepdim=True) - y[j]
            loss = penalty.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return score.eval().requires_grad_(False)


def learn(train, test, epochs=24):
    params = {"features": normal(train["features"], (0, 1))}
    params.update({k: normal(train[k], 0) for k in ARMS if k != "image"})
    x = features(train["features"], params["features"])
    tx = features(test["features"], params["features"])
    delta = torch.as_tensor(train["target"][:, 0], dtype=torch.float32)
    delta -= delta.mean(1, keepdim=True)
    scale = delta.square().mean().sqrt().clamp_min(1.0e-5)
    z = delta / scale
    n = len(tx)
    # A world and its fixed partner remain together for resampling. If a
    # donor has only one valid demonstration reuse it within that pair.
    games = np.unique(test["episode"])
    assert len(games) % 2 == 0 and np.array_equal(games, np.arange(len(games)))
    order = np.empty(n, dtype=int)
    for g, donor in zip(games, np.roll(games, len(games) // 2)):
        q = np.flatnonzero(test["episode"] == g)
        choices = np.flatnonzero(test["episode"] == donor)
        close = np.abs(test["t"][q, None] - test["t"][choices]).argmin(1)
        order[q] = choices[close]
    assert np.all(test["episode"][order] != test["episode"])
    all_scores = {}
    saved = dict(temperature=TEMP, params=params, scale=float(scale), readouts={}, seeds=list(SEEDS))
    for arm in ARMS:
        actual = channel(test, arm, params)
        for seed in SEEDS:
            net = fit(train, arm, seed, params, x, z, epochs)
            saved["readouts"][arm, seed] = net.state_dict()
            for swap in [False, True] if arm != "image" else [False]:
                name = arm + ("_swap" if swap else "")
                a = net(tx, actual[order] if swap else actual)[:, 0, :, 0].double().numpy()
                all_scores.setdefault(name, []).append(softmax(a / TEMP, axis=-1))
    return {k: np.stack(v) for k, v in all_scores.items()}, saved


def summaries(test, probs):
    benefit = test["target"]
    exact = test["accuracy"]
    base = np.full_like(benefit[:, 0], 1 / 49.0)
    fixed = dict(
        uniform=base, predictive=test["predictive"].astype(float), oracle=np.eye(49)[benefit[:, 0].argmax(-1)]
    )
    mixture = fixed | {k: v.mean(0) for k, v in probs.items()}
    episodes = test["episode"]
    assert all(np.allclose(t.sum(-1), 1.0, atol=1e-5) for t in mixture.values())
    # For seed variation, average benefits, never logits.
    seed_wins = {}
    for nm, arr in probs.items():
        seed_wins[nm] = ((arr - base) * benefit[None, :, 0]).sum(-1).mean(-1)
    result = dict(
        test=len(episodes),
        games=int(len(np.unique(episodes))),
        seeds=seed_wins,
        attr=[
            "layer_rms",
            "posterior_rms",
            "largest_logit_difference",
            "command_disagreement",
            "plan_max",
            "full_vs_replay",
        ],
        max_check=test["checks"].max(0),
        mean_check=test["checks"].mean(0),
    )
    for name, on in [
        ("all", episodes >= 0),
        ("early", test["t"] < 64),
        ("late", test["t"] >= 64),
        ("movement", np.isin(test["label"], [1, 2, 3, 4])),
        ("do", test["label"] == 5),
    ]:
        w = episodes[on]
        if len(np.unique(w)) < 4:
            continue
        acc = dict(episodes=len(np.unique(w)), sites=len(w))
        for arm, p in mixture.items():
            s = {}
            for ref in ("uniform", "image", "belief", "intent_swap"):
                a = p - mixture[ref]
                arr = [
                    (a * benefit[:, 0]).sum(1),
                    (a * benefit[:, 1]).sum(1),
                    (a * (benefit[:, 0] - benefit[:, 1])).sum(1),
                    (a * exact[:, 0]).sum(1),
                    (a * exact[:, 1]).sum(1),
                ]
                unit = w % (len(np.unique(episodes)) // 2) if "swap" in (arm + ref) else w
                s["vs_" + ref] = dict(
                    zip(
                        ["nats", "degraded", "detail_difference", "accuracy", "degraded_accuracy"],
                        estimate([k[on] for k in arr], unit),
                    )
                )
            u = benefit[:, 0] - benefit[:, 1]
            changed = test["logits"][:, 0].argmax(-1) != test["logits"][:, 1].argmax(-1)
            focus = np.exp(-(p * np.log(p.clip(1e-49))).sum(-1))
            unit = w % (len(np.unique(episodes)) // 2) if "swap" in arm else w
            s["own"] = dict(
                zip(
                    ["nats", "accuracy", "detail", "detail_changes_command", "effective_windows"],
                    estimate(
                        [
                            v[on]
                            for v in [
                                (p * benefit[:, 0]).sum(-1),
                                (p * exact[:, 0]).sum(-1),
                                (p * u).sum(-1),
                                (p * changed).sum(-1),
                                focus,
                            ]
                        ],
                        unit,
                    ),
                )
            )
            acc[arm] = s
        result[name] = acc
    return result


def run(tag, nt, ne):
    a, t, m = fetch(tag, "train", nt)
    b, d, m1 = fetch(tag, "dev", ne)
    assert m == m1 and not t.intersection(d)
    p, models = learn(a, b)
    name = tag + f"_{nt}_{ne}_gaze"
    models["model"] = m
    torch.save(models, HERE / "run" / tag / f"selectors_{nt}_{ne}.pt")
    np.savez_compressed(HERE / "run" / tag / f"choices_{nt}_{ne}.npz", **p)
    result = summaries(b, p) | dict(model=m, train=len(a["t"]), train_games=len(t), temperature=TEMP)
    (HERE / (name + ".json")).write_text(
        json.dumps(result, indent=1, allow_nan=False, default=lambda v: v.tolist()) + "\n"
    )
    print("eligible", len(a["t"]), len(b["t"]), "checks", result["mean_check"])
    for a in ("predictive", "image", "belief", "intent", "intent_swap", "oracle"):
        r = result["all"][a]
        print(
            a, "nats vs unif, sharp effect", np.round(r["vs_uniform"]["nats"], 6), np.round(r["own"]["detail"], 6)
        )
    print("intent over belief", np.round(result["all"]["intent"]["vs_belief"]["nats"], 6))
    print("intent over swap", np.round(result["all"]["intent"]["vs_intent_swap"]["nats"], 6))


def known():
    # Positive control for comparison code only. A visible coordinate
    # and a context bit jointly encode which of two commands is warranted.
    gen = np.random.default_rng(700)

    def fake(n):
        t = np.arange(n)
        x = gen.standard_normal((n, 49, 512)).astype("f")
        sign = gen.choice([-1.0, 1.0], n)
        q = sign[:, None] * np.ones((n, 256), "f")
        x[:, :, :64] = np.arange(49)[None, :, None] / 49.0
        s = sign[:, None] * (np.linspace(-0.5, 0.5, 49)[None])
        return dict(
            episode=t,
            t=t % 128,
            label=t % 2,
            logits=np.zeros((n, 2, 49, 17)),
            checks=np.zeros((n, 6)),
            belief=gen.normal(size=(n, 256)),
            intent=q,
            features=x,
            target=np.stack([s, s / 2], axis=1),
            accuracy=np.stack([s, s], axis=1) > 0,
            predictive=np.full_like(s, 1 / 49.0),
        )

    a, b = fake(160), fake(256)
    p, _ = learn(a, b)
    r = summaries(b, p)
    print(r["all"]["intent"]["vs_intent_swap"]["nats"])
    assert r["all"]["intent"]["vs_intent_swap"]["nats"][1] > 0.2
    assert np.max(np.abs(r["all"]["uniform"]["vs_uniform"]["nats"])) == 0.0
    control = dict(
        initial_52_six_epochs_row_swap=[0.31426191733707654, 0.1938486936565598, 0.43727013727876046],
        initial_pass=False,
        threshold=0.2,
        paired_donors=128,
        epochs=24,
        corrected_test=r["all"]["intent"]["vs_intent_swap"]["nats"],
        negative_test=r["all"]["uniform"]["vs_uniform"]["nats"],
    )
    (HERE / "known_answer.json").write_text(json.dumps(control, indent=1) + "\n")
    print("positive control OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) == 1:
        known()
    else:
        run(sys.argv[1], *map(int, sys.argv[2:]))
