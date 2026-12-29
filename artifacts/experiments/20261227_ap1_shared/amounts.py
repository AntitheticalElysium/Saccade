"""Can the agent name the amount on clean injuries? No cue about a hit is supplied."""

import numpy as np
import sys, gc
from forecast import R, REVIEW, setup
from outcomes import save, gather
from paired import estimate
from design import meta


def masks():
    q = dict(np.load(REVIEW / "craftax_metadata.npz"))
    mag = meta()["zombie_damage"].astype(int)
    count = np.load(REVIEW / "contacts.npz")["attacks"]
    clean = (
        (count == 1)
        & ~q["sleep"]
        & (q["health"] > 5)
        & (q["new_ach"] == 0)
        & (abs(q["reward"] + 0.1 * mag[:, None]) < 1.0e-5)
    )
    t = q["clock"].astype(int)
    before = np.array([np.searchsorted(z[on], z // 64 * 64) for z, on in zip(t, clean)])
    past = np.array([np.searchsorted(z[on], z) for z, on in zip(q["life"], clean)])
    later = clean & (before > 0) & (t + 1 >= 1265)
    available = clean & (before > 0)
    from_old = later & (past >= before)
    high = later & (mag[:, None] > 2)
    assert not q["death"][clean].any() and int(high.sum()) == 350
    return (
        q,
        mag,
        clean,
        dict(
            all=clean,
            available=available,
            late=later,
            prior_only=from_old,
            prior_high=from_old & high,
            late_high=high,
            none=clean & (before == 0),
            nondefault=later & (mag[:, None] != 2),
            **{"damage_" + str(k): later & (mag[:, None] == k) for k in range(1, 6)},
        ),
    )


def run(role, age):
    p, x = setup(role, age)
    m, cfg = p.load()
    t = p.torch
    q, mag, clean, groups = masks()
    bins = m.outcome.bin_of(-0.1 * t.arange(1, 6))
    assert len(bins.unique()) == 5
    base = R / f"costs_{role}_{age}"
    base.mkdir(exist_ok=True)
    _, saved, _ = gather(role, age)
    with t.no_grad():
        for i in range(144):
            path = base / f"{i:03d}.npz"
            if path.exists():
                continue
            ev = x.prep(m, cfg, i)
            c = ev["c"]
            keep = ~c["first"][0]
            np.testing.assert_allclose(c["reward"][0, keep].numpy(), q["reward"][i])
            rows = []
            for j, mode in [(0, "own"), (2, "none"), (3, "life")]:
                b = m.belief
                arg = (x.newask if p.NEW else x.oldask)(b, ev, None if mode == "none" else ev["theta"], mode)
                z = b.final_norm(x.stacked(b, ev, arg, 3, 6))
                pred = t.cat([t.zeros_like(z[:, :1]), z[:, 1::2][:, :-1]], 1) * (~c["first"])[..., None]
                out = m.outcome
                lp = out.bin_logp(out.features(pred[0], None))[keep]
                factual = lp.gather(1, out.bin_of(c["reward"][0, keep])[:, None]).flatten().numpy()
                assert np.abs(factual - saved[i, j, :, 0]).mean() < 1.0e-4
                rows.append(lp[clean[i]][:, bins].cpu().numpy())
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, values=np.stack(rows, 1))
            path.with_suffix(".tmp").replace(path)
            del ev, c
            if i % 8 == 0:
                p.note(age, role, i)
            gc.collect()
    assert not t.cuda.is_initialized()


def heuristics(q, where):
    last = []
    mode = []
    for i, j in zip(*np.where(where)):
        early = q["clock"][i] < int(q["clock"][i, j]) // 64 * 64
        reward = q["reward"][i, early]
        ix = np.rint(-10 * reward).astype(int)
        a = ix[(ix >= 1) & (ix <= 5) & (np.abs(ix + 10 * reward) < 1.0e-5)]
        h = np.bincount(a, minlength=6)
        last.append(int(a[-1]) if len(a) else 2)
        mode.append(2 if h[2] == h.max() else h.argmax())
    return np.asarray(last), np.asarray(mode)


def report(role, k):
    q, mag, clean, sets = masks()
    ix = np.where(clean)[0]
    truth = mag[ix]
    last, mode = heuristics(q, clean)
    out = dict(role=role, age=k, groups={})
    values = np.concatenate([np.load(R / f"costs_{role}_{k}/{j:03d}.npz")["values"] for j in range(144)]).astype(
        float
    )
    assert values.shape == (len(ix), 3, 5) and np.isfinite(values).all()
    v = np.exp(values)
    total = v.sum(-1)
    probability = v / total[..., None]
    choice = values.argmax(-1) + 1
    confidence = np.take_along_axis(probability, truth[:, None, None] - 1, axis=-1)[:, :, 0]
    likelihood = np.take_along_axis(values, truth[:, None, None] - 1, axis=-1)[:, :, 0]
    correct = (choice == truth[:, None]).astype(float)
    for name, mask in sets.items():
        m = mask[clean]
        ids = ix[m]
        if not len(ids):
            continue
        cond = out["groups"][name] = dict(
            events=m.sum(), worlds=len(np.unique(ids)), by_true_amount=np.bincount(truth[m], minlength=6)[1:]
        )
        scores = dict(
            recent_guess=(last == truth),
            common_guess=(mode == truth),
            always2=truth == 2,
            gain_accuracy=correct[:, 0] - correct[:, 1],
            gain_previous_lives=correct[:, 0] - correct[:, 2],
            gain_forecast=likelihood[:, 0] - likelihood[:, 1],
            gain_forecast_lives=likelihood[:, 0] - likelihood[:, 2],
            gain_conditional=np.log(confidence[:, 0]) - np.log(confidence[:, 1]),
            gain_conditional_lives=np.log(confidence[:, 0]) - np.log(confidence[:, 2]),
            gain_recent=correct[:, 0] - (last == truth),
            gain_mode=correct[:, 0] - (mode == truth),
        )
        for column, label in enumerate(("own", "absent", "one_life")):
            p = probability[m, column]
            stats = dict(
                accuracy=correct[m, column],
                amount_mass=confidence[m, column],
                harm_mass=total[m, column],
                nll=-likelihood[m, column],
                mean=p @ np.arange(1.0, 6.0),
            )
            confusion = np.zeros((5, 5), int)
            np.add.at(confusion, (truth[m] - 1, choice[m, column] - 1), 1)
            cond[label] = dict(
                confusion=confusion.tolist(), **dict(zip(stats, estimate(list(stats.values()), ids)))
            )
        cond["differences"] = dict(zip(scores, estimate([y[m].astype(float) for y in scores.values()], ids)))
        print(
            role,
            k,
            name,
            len(ids),
            "accuracy (own/off/one life/last/mode)",
            np.round(
                [cond[a]["accuracy"][0] for a in ("own", "absent", "one_life")]
                + [cond["differences"][a][0] for a in ("recent_guess", "common_guess")],
                4,
            ),
            flush=True,
        )
    save(f"amounts_{role}_{k}", out)


if __name__ == "__main__":
    who = sys.argv[1]
    age = int(sys.argv[2])
    run(who, age)
    report(who, age)
