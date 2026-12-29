"""Matched exposure comparison. No new predictor or censoring by answers."""

import time, json, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np, torch
import interval_data as D, interval_fit as I, interval_eval as J
import walk_data as W
from walk_data import E, ROOT, CONDITIONS, SIGNALS, drift
import confidence as L
import trajectory_data as TD
from variants import replacement

HERE = D.DIR / "mixed"
HERE.mkdir(exist_ok=True)


def change(pose, g, condition):
    # Three starts per walk. One random later change in level per condition.
    condition = condition.removeprefix("switch_from_")
    trajectories = []
    for j, p in enumerate(pose.astype("float64")):
        r = np.random.default_rng([973, g, j])
        border = int(r.integers(200, 801))
        k = CONDITIONS.index(condition)
        direction = 1 if r.uniform() > 0.5 else -1
        finish = CONDITIONS[(k + direction) % 3]
        actual = drift.between(p[:-1], p[1:])

        def stream(grade):
            if grade == "clean":
                return actual
            return drift.sensed(p, drift.ROBOTS[grade], np.random.default_rng([28613, g, j, k]))

        a, b = stream(condition), stream(finish)
        motion = np.concatenate([a[:border], b[border:]], 0)
        post = W.optics.integrate(torch.tensor(motion)).numpy()
        trajectories.append(np.vstack([np.zeros(3), post]))
    return np.stack(trajectories).astype("float32")


def prepare():
    tic = time.monotonic()
    dist = W.reach()
    for g in (*E.FIT, *E.EARLY):
        dest = HERE / f"streams-{g}.pt"
        if dest.exists():
            continue
        p, cmd = D.inputs(g)
        new = []
        local = []
        for kind in CONDITIONS:
            with patch.object(W, "perceived", change):
                z = TD.pack(g, p, "switch_from_" + kind, dist)
            if kind == "clean":
                cuts = np.array([np.random.default_rng([973, g, j]).integers(200, 801) for j in range(24)])
                assert abs(z["y"][TD.FOLLOW[None, :] <= cuts[:, None]]).max() < 0.0001
                assert abs(z["y"][TD.FOLLOW[None, :] > cuts[:, None]]).max() > 0.005
            new.append(z)
            pose = change(p["pose"], g, kind)
            seen = []
            for j in range(len(pose)):
                r = {k: q[j] for k, q in p.items()}
                seen.append(torch.stack([D.local_sensor(pose[j], r, cmd[j], s) for s in SIGNALS]))
            local.append(torch.stack(seen))
        fields = {k: torch.from_numpy(np.stack([r[k] for r in new], 1)) for k in new[0]}
        fields["local"] = torch.stack(local, 1)
        torch.save(fields, dest.with_suffix(".tmp"))
        dest.with_suffix(".tmp").replace(dest)
        print(g, round(time.monotonic() - tic, 2), flush=True)


def alternate(groups, seed):
    q = L.bank(groups)
    x = [
        torch.load(HERE / f"streams-{g}.pt", map_location="cpu", mmap=True, weights_only=True) for g in groups
    ]
    changed = {k: torch.cat([v[k] for v in x]) for k in x[0] if k != "local"}
    ready = lambda g, c: x[groups.index(g)]["local"][:, CONDITIONS.index(c)]
    with patch.object(L, "bank", lambda _: {**q, **changed}), patch.object(D, "ready", ready):
        return I.data(groups, seed)


def combo(groups, seed):
    plain = I.data(groups, seed)
    changed = alternate(groups, seed)
    both = {}
    for k, p in plain.items():
        shape = (3, 2, -1, *p.shape[1:])
        both[k] = torch.cat([p.reshape(shape), changed[k].reshape(shape)], 2).flatten(0, 2)
    return both


def dest(mode, typ, seed):
    return HERE / f"{mode}-{typ}-{seed}.pt"


def train():
    table = {}
    for seed in E.SEEDS:
        train = combo(E.FIT, seed)
        stop = combo(E.EARLY, seed)
        stats = I.cap(train)
        sheet = table[str(seed)] = {}
        for typ in I.TYPES:
            for mode in I.NAMES:
                f = dest(mode, typ, seed)
                if f.exists():
                    p = torch.load(f, map_location="cpu", weights_only=True)
                else:
                    p = I.fit_one(train, stop, mode, typ, seed, stats)
                    torch.save(p, f.with_suffix(".part"))
                    f.with_suffix(".part").replace(f)
                sheet[f"{mode}-{typ}"] = {k: v for k, v in p.items() if k not in ("state", "logs")}
        del train, stop
    scores = {}
    for name in table[str(E.SEEDS[0])]:
        both = [d[name] for d in table.values()]
        if min(v["retention"] for v in both) >= 0.9:
            scores[name] = float(np.mean([v["risk"] for v in both]))
    winner = min(scores, key=scores.get)
    print("validation", winner, scores, flush=True)
    (ROOT / "exposure_fit.json").write_text(
        json.dumps(dict(winner=winner, validation=scores, fits=table), indent=1) + "\n"
    )


def grade(name):
    # Same judge as the stationary exposure arm. Only the directory of weights/outputs changes.
    f = replacement(
        J.grade,
        [("interval_fit.json", "exposure_fit.json"), ('f"interval_{name}.json"', 'f"exposure_{name}.json"')],
    )
    with patch.object(I, "dest", dest):
        f(name)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "prepare":
            prepare()
        elif arg == "train":
            train()
        else:
            grade(arg)
