"""Unfamiliar sensor faults and body-only interventions. No fitting, sensor flags or serving."""

from unittest.mock import patch
import sys, time, json
import numpy as np
import torch
import confidence as L, confidence_eval as CE, trust as T
import interval_data as D, interval_fit as I, interval_density as U
from walk_data import E, B, ROOT
from walk_data import TIMES, RUN, SIGNALS, CONDITIONS, drift, turn
import walk_data as W
import walk, transfer

TEST = (136, 137)
KINDS = ("clean", "small", "good", "poor", "no_yaw", "yaw_jitter", "patch_slip", "scale", "yaw_bias")


def damage(pose, g, kind):
    if kind in W.CONDITIONS:
        return W.perceived(pose, g, kind)
    out = []
    controls = {
        "small": (0.002, 0.002, 0.15),
        "no_yaw": (0.05, 0.05, 0.0),
        "yaw_jitter": (0.0, 0.0, 5.0),
        "patch_slip": (0.05, 0.0, 0.0),
    }
    for j, p in enumerate(pose.astype("float64")):
        u = drift.between(p[:-1], p[1:])
        sign = -1 if (g + j // 2) % 2 else 1
        if kind in controls:
            u = drift.sensed(p, controls[kind], np.random.default_rng([28439, g, j]))
        elif kind == "scale":
            u[:, :2] *= 1.0 + sign * 0.05
        elif kind == "yaw_bias":
            u[:, 2] += np.linalg.norm(u[:, :2], axis=-1) * sign * np.deg2rad(5.0) / 100.0
        else:
            raise KeyError(kind)
        y = W.optics.integrate(torch.from_numpy(u)).numpy()
        out.append(np.vstack([np.zeros(3), y]))
    return np.stack(out).astype("float32")


def pack(raw, action, g, dist, k):
    p = damage(raw["pose"], g, k)
    S = TIMES[::8]
    eye = raw["estimated"]
    if k in W.CONDITIONS:
        full = CE.supplied(g, k)
        array = D.ready(g, k)[:, 1]
        return dict(
            pose=p,
            slot=full["s"][:, ::8],
            message=full["estimated"][:, :, ::8],
            feat=full["estimated_fields"][:, ::8],
            x=array,
        )
    with patch.object(W, "TIMES", S):
        slots = W.choose(p, dist)
        signal, feed = W.all_features(raw, g, p, slots, "estimated")
    rows = []
    for j in range(len(action)):
        x = {n: v[j] for n, v in raw.items()}
        rows.append(D.local_sensor(p[j], x, action[j], "estimated"))
    return dict(pose=p, slot=slots, message=signal, feat=feed.half().numpy(), x=torch.stack(rows))


def models():
    result = {}
    for name in I.NAMES:
        for s in E.SEEDS:
            with patch.object(I, "dest", lambda m, t, seed: U.file(True, m, t, seed)):
                result[name, s] = I.saved(name, "interval", s)[0]
    return result


def indicator(net, x):
    z = net.evidence(x)
    return torch.stack([(z[:, q] - z[:, q - 64]) / 64 for q in range(129, 994, 64)], 1).numpy()


def ablate(nets, clean, poor):
    result = {}
    for name in (
        "clean",
        "noisy",
        "restore_longitudinal",
        "restore_lateral",
        "restore_angular",
        "restore_body",
        "restore_view",
        "wrong_command",
    ):
        x = poor.clone()
        if name == "clean":
            x = clean
        if name == "restore_body":
            x[:, :, :21] = clean[:, :, :21]
        if name == "restore_view":
            x[:, :, 21:] = clean[:, :, 21:]
        if name == "wrong_command":
            x[:, :, 9:21] = x[:, :, 9:21].roll(2, 0)
        for i, field in enumerate(("longitudinal", "lateral", "angular")):
            if name == "restore_" + field:
                x[:, :, [i, i + 3, i + 6]] = clean[:, :, [i, i + 3, i + 6]]
        result[name] = np.stack([indicator(nets["joint", s], x) for s in E.SEEDS])
    return result


def summarize(a):
    get = lambda k: np.stack([np.concatenate([v[k] for v in cases]) for cases in a])
    m = get("maze")[0]
    count = get("file")[0]
    result = dict(n=len(m), odometer=E.interval(get("miss")[0], m), file=E.interval(count, m))
    for key in ["raw", "trusted", "body", "view", "joint"]:
        x = get(key)
        z = x.mean(0)
        result[key] = dict(
            rate=E.interval(z, m),
            gain=E.interval(z - count, m),
            vs_history=E.interval(z - get("trusted").mean(0), m),
            fit=(x - count).mean(1).tolist(),
        )
        if key != "raw":
            result[key]["weight"] = float(get(key + "_accept").mean())
    return result


@torch.no_grad()
def run():
    t = time.monotonic()
    nets = models()
    stamp = T.selected()
    course = TIMES[::8]
    calibrations = {s: L.restore("time", s)[0] for s in E.SEEDS}
    dist = W.reach()
    questions, totals = transfer.panel(TEST)
    tab = {}
    controls = []
    allcases = {}
    for g in TEST:
        art, act = D.inputs(g)
        original = art["pose"]
        pop, rho = CE.static(RUN / f"population{g}.npz")
        j, r, _, when, c = questions[questions[:, 0] == g, 1:].T
        keep = {}
        for condition in KINDS:
            q = pack(art, act, g, dist, condition)
            if condition in ("clean", "poor"):
                keep[condition] = q["x"]
            p = q["pose"]
            true = turn(-original[j, when, 2], original[j, r, :2] - original[j, when, :2])
            bad = turn(-p[j, when, 2], p[j, r, :2] - p[j, when, :2])
            distance = np.linalg.norm(true - bad, axis=-1)
            size = len(p)
            # Use only real support times, leaving no other entries available.
            whole = lambda a, dim: np.repeat(a, 8, axis=dim)
            full = dict(
                s=whole(q["slot"], 1),
                estimated=whole(q["message"], 2),
                estimated_fields=whole(q["feat"], 1),
                pose=p,
            )
            for i, seed in enumerate(E.SEEDS):
                model = calibrations[seed]
                fields = CE.params(model, full, "estimated", i, course)
                active = CE.sequence(fields, model.head.softmax(0).view(1, 4, 1, 1), (pop[i], rho))
                label, base, h, proposal, predict, feat, valid = T.output_at(
                    model, fields, active, questions, full, art, g, "estimated"
                )
                table = dict(
                    file=base.astype(float), maze=label, raw=predict(proposal).astype(float), miss=distance
                )
                for key in ("trusted", *I.NAMES):
                    if key == "trusted":
                        a = T.readout(feat, stamp[str(seed)])["selected"]
                    else:
                        net = nets[key, seed]
                        trace = net.evidence(q["x"])
                        a = net.confidence(feat[:, 1:3], trace, *[torch.as_tensor(x) for x in (j, when, r)])
                    a[~torch.as_tensor(valid)] = 0.0
                    table[key] = predict(a[:, None] * proposal).astype(float)
                    table[key + "_accept"] = a.numpy()
                allcases.setdefault((condition, seed), []).append(table)
            print(g, condition, round(time.monotonic() - t, 1), flush=True)
        controls.append(ablate(nets, keep["clean"], keep["poor"]))
    for condition in KINDS:
        rates = summarize([allcases[condition, seed] for seed in E.SEEDS])
        if condition in W.CONDITIONS:
            ref = json.load(open(ROOT / "density_change_sensor.json"))["results"][condition + "-estimated"][
                "all"
            ]
            assert abs(rates["joint"]["rate"][0] - ref["joint-interval"]["placement"][0]) < 0.00001
        tab[condition] = rates
        print(
            condition,
            *[
                round(z, 4)
                for z in (
                    rates["odometer"][0],
                    rates["file"][0],
                    rates["trusted"]["gain"][0],
                    rates["joint"]["gain"][0],
                    rates["joint"]["weight"],
                )
            ],
            flush=True,
        )
    signals = {}
    join = lambda k: np.concatenate([c[k] for c in controls], axis=1).mean(0)
    for k in controls[0]:
        u = join(k)
        signals[k] = dict(
            mean=float(u.mean()), median=float(np.median(u)), vs_clean=U.auc(u.ravel(), join("clean").ravel())
        )
    (ROOT / "faults.json").write_text(
        json.dumps(dict(groups=totals, signals=signals, arms=tab), indent=1) + "\n"
    )


if __name__ == "__main__":
    run()
