"""Separate retaining a camera relationship from re-reading its filed coordinates."""

import sys, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import binding as B
from binding import E, Context, ROOT, TRIALS, H, network
from survey import turn
from cohort import RAY

RUNS = TRIALS / "answers"


def panels(case, seeds=E.SEEDS):
    # Keep only the comparison from each start. Everything else is paired.
    data = B.assemble(E.DEV, case, seeds[0])
    data["all"] = torch.stack(
        [data["message"]] + [B.assemble(E.DEV, case, s)["message"] for s in seeds[1:]], 1
    )
    return data


def only(d, inds):
    return {k: v[inds] for k, v in d.items()}


def scores(g):
    return np.stack([np.load(E.OUT / f"native2/{g}-{j}.npz")["reward"] for j in range(24)])


def maperr(data, source):
    # Translating a camera also translates the held-out ray relative to that camera.
    # Compare the original and interpreted ANSWER to the same true target.
    u = np.zeros_like(data["endpoint"].numpy())
    if source == "correct":
        return u
    s = data["s"].numpy()
    g = data["g"].numpy()
    j = data["j"].numpy()
    t = data["t"].numpy()
    for idx in np.unique(g):
        rows = np.where(g == idx)[0]
        w = s[rows]
        track = j[rows]
        f = E.sensor(idx)
        when = np.stack([w, w, w - 16], -1)
        ray = np.array([36, 44, 40])
        a = (track[:, None, None], when, ray)
        off = f["estimated"][a] - f["correct"][a]
        d = off[..., None] * RAY[ray, :2]
        u[rows] = turn(f["pose"][track[:, None, None], when, 2] - f["pose"][track, t[rows], 2, None, None], d)
    return u


def load_model(net, arm, seed):
    ck = torch.load(TRIALS / f"{arm}-{seed}.pt", weights_only=True, map_location="cpu")
    assert B.sha(Path(B.__file__)) == ck["formula"] and ck["arm"] == arm
    m = B.Model(net.belief, arm)
    m.load_state_dict(ck["state"])
    m.requires_grad_(False).eval()
    return m, ck["step"]


def diff(a, b):
    return (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1.0e-6)


@torch.no_grad()
def predict(model, net, deck, d, q, arm, full, reward):
    rows = []
    times = H if full else (8,)
    amount = max(times)
    for ids in torch.arange(len(d["g"])).split(32):
        x, st = B.batch(d, ids, deck, amount)
        cue, old, info = B.choose(d, ids, q)

        def answer(signal, measured=None, erase=False, zero=False, swapped=False):
            multi = measured is None and not (erase or zero or swapped)
            y, b = model(
                x if multi else x[:, :17],
                st,
                cue,
                old if measured is None else measured,
                signal,
                at=times if multi else (8,),
                erase=erase,
                mask=zero,
            )
            return (y - old[:, None] if arm == "direct" else y), b

        out, b = answer(info)
        result = {f"delay{u}": out[:, j] for j, u in enumerate(times)}
        if full:
            zero = info * 0
            result["no_sight"] = answer(zero, measured=old)[0][:, 0]
            result["swapped"] = answer(info.flip(1), swapped=True)[0][:, 0]
            result["erased"] = answer(info, erase=True)[0][:, 0]
            result["absent"] = answer(zero, zero=True)[0][:, 0]
            # Disrupt one link, keep the second asker's own correction unchanged.
            partial = info.clone()
            partial[:, 0] = 0
            result["first_missing"] = answer(partial, swapped=True)[0][:, 0]
            # Native predicted reward after executing the recorded command, prior to the following image.
            moment = d["t"][ids] + 8
            future = torch.stack(
                [
                    reward[g][j, t + 1]
                    for g, j, t in zip(d["g"][ids].tolist(), d["j"][ids].tolist(), moment.tolist())
                ]
            )
            base = net.belief
            raw = x[:, :18]
            yr = base.final_norm(raw + base.mixers[-1](base.norms[-1](raw), st)[0])
            corrected = torch.cat([(raw[:, 0] + model.signal(cue, old, info))[:, None], raw[:, 1:]], 1)
            scored = model.last(corrected + model.mixer(model.norm(corrected), st)[0])
            yraw = model.last(raw + model.mixer(model.norm(raw), st)[0])
            assert (scored[:, 16] - b[:, times.index(8)]).abs().max() < 0.0001
            actual = lambda b: -net.outcome.reward_logp(net.outcome.features(b[:, -1], None), future)
            result.update(
                drift=diff(scored[:, 16], yr[:, 16]),
                drift_plain=diff(yraw[:, 16], yr[:, 16]),
                drift_pred=diff(scored[:, 17], yr[:, 17]),
                when_written=diff(scored[:, 0], yr[:, 0]),
                on_pay=future,
                after=actual(scored),
                plain=actual(yraw),
                parent=actual(yr),
            )
        rows.append(result)
    return {k: torch.cat([a[k] for a in rows]).numpy() for k in rows[0]}


def evaluate(arm):
    net, _, details = network(2)
    deck = Context(net.belief.mixers[-1], E.DEV)
    reward = {g: torch.from_numpy(scores(g)) for g in E.DEV}
    RUNS.mkdir(exist_ok=True)
    tic = time.monotonic()
    for case in ("independent", "clean", "one", "common", "wrong"):
        path = RUNS / f"{arm}-{case}.npz"
        if path.exists():
            continue
        d = panels(case)
        rec = {}
        for q, source in enumerate(("correct", "estimated")):
            for a, seed in enumerate(E.SEEDS):
                model, step = load_model(net, arm, seed)
                keep = d["kind"] == 0
                sub = only(d, keep)
                sub["message"] = sub["all"][:, a]
                rows = predict(model, net, deck, sub, q, arm, case == "independent", reward)
                for k, v in rows.items():
                    rec.setdefault(source + "_" + k, []).append(v)
                if case == "independent":
                    miss = only(d, ~keep)
                    miss["message"] = miss["all"][:, a]
                    remainder = predict(model, net, deck, miss, q, arm, False, None)
                    rec.setdefault(source + "_weak", []).append(remainder["delay8"])
                print(arm, case, source, seed, step, round(time.monotonic() - tic, 1), flush=True)
        with path.with_suffix(".tmp").open("wb") as s:
            np.savez(s, **{k: np.stack(v) for k, v in rec.items()})
        path.with_suffix(".tmp").replace(path)
    return


def secondary(d, v, source):
    maze = (24 * d["g"] + d["j"]).numpy()
    err = d["error"].numpy()
    c = v[source + "_delay8"]
    shift = c - v[source + "_first_missing"]
    # Selectivity when only one old comparison is removed.
    responsive = np.linalg.norm(shift, axis=-1).mean(0)
    y = err[None] + c
    raw = np.linalg.norm(err, axis=-1)
    endpoint = maperr(d, source)
    unmoved = np.linalg.norm(err[:, :, None] + endpoint, axis=-1)
    updated = np.linalg.norm(y[:, :, :, None] + endpoint, axis=-1)
    shift = unmoved - updated.mean(0)

    def subset(k):
        f = d[k].numpy()[..., 2]
        out = {}
        for title, ids in [("side_columns", slice(0, 2)), ("earlier", slice(2, 3))]:
            z = f[..., ids]
            if not z.any():
                continue
            out[title] = dict(
                n=int(z.sum()),
                worlds=len(np.unique(maze[z.any((1, 2))])),
                raw=E.interval(unmoved[..., ids], maze, z),
                updated=E.interval(updated.mean(0)[..., ids], maze, z),
                gain=E.interval(shift[..., ids], maze, z),
            )
        return out

    pay = lambda k: v[source + "_" + k].mean(0)
    cost = pay("after") - pay("parent")
    return dict(
        target_change=E.interval(responsive[:, 0], maze),
        bystander_change=E.interval(responsive[:, 1], maze),
        selective=E.interval(responsive[:, 0] - responsive[:, 1], maze),
        hidden_since_update=subset("absent"),
        beyond_frustum_65=subset("unseen"),
        pred_belief_shift=E.interval(pay("drift_pred"), maze),
        belief_shift=E.interval(pay("drift"), maze),
        weight_only_shift=E.interval(pay("drift_plain"), maze),
        at_injection=E.interval(pay("when_written"), maze),
        rewards=int((pay("on_pay") > 0).sum()),
        parent_forecast_nll=E.interval(pay("parent"), maze),
        weight_only_nll=E.interval(pay("plain"), maze),
        after_nll=E.interval(pay("after"), maze),
        nll_change=E.interval(cost, maze),
    )


def summary(arms):
    results = {arm: {} for arm in arms}
    for case in ("independent", "clean", "common", "one", "wrong"):
        d = E.load(E.DEV, case, "correct")
        keep = d["kind"] == 0
        sub = only(d, keep)
        for arm in arms:
            for source in ("correct", "estimated"):
                path = RUNS / f"{arm}-{case}.npz"
                if not path.exists():
                    continue
                with np.load(path) as v:
                    reps = results[arm].setdefault(source, {})
                    if case == "independent":
                        keys = [f"delay{h}" for h in H] + [
                            "no_sight",
                            "swapped",
                            "erased",
                            "absent",
                            "first_missing",
                        ]
                        for which in keys:
                            reps[which] = E.metrics(sub, v[source + "_" + which])
                        for i in [1, 2]:
                            reps["weak" + str(i)] = E.metrics(only(d, ~keep), v[source + "_weak"], i)
                        reps["tests"] = secondary(sub, v, source)
                    else:
                        reps[case] = E.metrics(sub, v[source + "_delay8"])
    for arm in arms:
        for source, q in results[arm].items():
            print(arm, source, {k: round(v["mean"][0], 3) for k, v in q.items() if k != "tests"}, flush=True)
            print("drift", q["tests"]["belief_shift"][0], "nll", q["tests"]["nll_change"], flush=True)
    (ROOT / ("binding.json" if len(arms) == 3 else "run/partial_" + arms[0] + ".json")).write_text(
        json.dumps(results, indent=1) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        summary(sys.argv[2:])
    else:
        for arm in sys.argv[1:]:
            evaluate(arm)
