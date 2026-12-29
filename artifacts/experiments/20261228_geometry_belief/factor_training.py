"""Independent motion perturbations. Frozen geometry and displacement likelihood.
No further training condition will be selected using a test score."""

from pathlib import Path
from unittest.mock import patch
import sys, json, time
import torch, numpy as np
import interval_density as U
import interval_fit as I, interval_data as D
import trajectory_data as TD
import walk_data as W
import confidence as L
import faults as F
import transfer as X
from variants import replacement
from walk_data import E, ROOT, CONDITIONS, SIGNALS, drift

DIR = U.FOLDER / "crossed"
DIR.mkdir(exist_ok=True)
FURTHER = (132, 133)


def crossed_motion(path, grade, g, j, slot, mixed):
    if grade == "clean":
        return drift.between(path[:-1], path[1:])
    amplitude = drift.ROBOTS[grade]
    r = np.random.default_rng([3191, g, j, slot, int(mixed), CONDITIONS.index(grade)])
    mask = r.integers(1, 16)  # Nonempty subset of independent slip, longitudinal, sideways, yaw.
    obs = drift.between(path[:-1], path[1:])
    size = np.linalg.norm(obs[:, :2], axis=-1, keepdims=True)
    ground = (size.cumsum() // drift.GROUND).astype(int)
    moved = obs.copy()
    stretch = amplitude[0] * r.normal(size=ground[-1] + 1)[ground, None]
    eps = amplitude[1] * size * r.normal(size=(len(size), 2))
    turn = np.deg2rad(amplitude[2]) * np.sqrt(size / 100) * r.normal(size=(len(size), 1))
    if mask & 1:
        moved[:, :2] += obs[:, :2] * stretch
    if mask & 2:
        moved[:, 0] += eps[:, 0]
    if mask & 4:
        moved[:, 1] += eps[:, 1]
    if mask & 8:
        moved[:, 2:] += turn
    return moved


def change(pose, g, kind, mixed):
    paths = []
    start = CONDITIONS.index(kind)
    for j, p in enumerate(pose.astype("float64")):
        r = np.random.default_rng([973, g, j])
        cut = int(r.integers(200, 801))
        stop = CONDITIONS[(start + (1 if r.uniform() > 0.5 else -1)) % 3]
        old = crossed_motion(p, kind, g, j, start, mixed)
        if mixed:
            old[cut:] = crossed_motion(p, stop, g, j, start, mixed)[cut:]
        path = W.optics.integrate(torch.from_numpy(old)).numpy()
        v = np.vstack([np.zeros(3), path])
        if kind == "clean":
            assert abs(v[: cut + 1] - p[: cut + 1]).max() < 1.0e-5
        paths.append(v)
    return np.stack(paths).astype("float32")


def prepare():
    dist = W.reach()
    tick = time.monotonic()
    for g in (*E.FIT, *E.EARLY):
        raw, act = D.inputs(g)
        for phase in (False, True):
            dst = DIR / f"data-{g}-{phase}.pt"
            if dst.exists():
                continue
            pack = []
            local = []
            for k in CONDITIONS:
                pos = change(raw["pose"], g, k, phase)
                with patch.object(W, "perceived", lambda *args: pos):
                    v = TD.pack(g, raw, "crossed", dist)
                pack.append(v)
                a = []
                for j, c in enumerate(act):
                    row = {n: y[j] for n, y in raw.items()}
                    a.append(torch.stack([D.local_sensor(pos[j], row, c, src) for src in SIGNALS]))
                local.append(torch.stack(a))
            q = {k: torch.from_numpy(np.stack([v[k] for v in pack], 1)) for k in pack[0]}
            q["local"] = torch.stack(local, 1)
            torch.save(q, dst.with_suffix(".tmp"))
            dst.with_suffix(".tmp").replace(dst)
        print(g, round(time.monotonic() - tick, 1), flush=True)


def samples(groups, seed):
    original = L.bank(groups)
    parts = []
    for phase in (False, True):
        stored = [
            torch.load(DIR / f"data-{g}-{phase}.pt", weights_only=True, mmap=True, map_location="cpu")
            for g in groups
        ]
        q = {k: torch.cat([w[k] for w in stored]) for k in stored[0] if k != "local"}
        ready = lambda g, c: stored[groups.index(g)]["local"][:, CONDITIONS.index(c)]
        with patch.object(L, "bank", lambda _: {**original, **q}), patch.object(D, "ready", ready):
            parts.append(I.data(groups, seed))
    result = {}
    for k, p in parts[0].items():
        shape = (3, 2, -1, *p.shape[1:])
        result[k] = torch.cat([q[k].reshape(shape) for q in parts], 2).flatten(0, 2)
    return result


def checkpoint(seed):
    return DIR / f"{seed}.pt"


def train():
    fn, _ = U.methods(True)
    for seed in E.SEEDS:
        dst = checkpoint(seed)
        if dst.exists():
            continue
        x, y = samples(E.FIT, seed), samples(E.EARLY, seed)
        ck = fn(x, y, "joint", "interval", seed, I.cap(x))
        torch.save(ck, dst.with_suffix(".part"))
        dst.with_suffix(".part").replace(dst)
        del x, y


def modelset():
    models = F.models()
    for k in E.SEEDS:
        with patch.object(I, "dest", lambda *a: checkpoint(k)):
            models["crossed", k] = I.saved("joint", "interval", k)[0]
    return models


def score_earlier(cohort):
    # The evaluator chooses the same inputs and cutoff regardless of quality. Fix its pick.
    routine = replacement(
        U.J.grade,
        [
            (
                'decision = json.loads((ROOT / "interval_fit.json").read_text())',
                "decision=dict(winner='joint-interval')",
            ),
            ('f"interval_{name}.json"', 'f"component_{name}.json"'),
        ],
    )

    def sets(m, t, k):
        return checkpoint(k) if (m, t) == ("joint", "interval") else U.file(True, m, t, k)

    with patch.object(I, "dest", sets):
        routine(cohort)


def more(p, g, kind):
    if kind != "smooth_slip":
        return F.damage(p, g, kind)
    paths = []
    for j, z in enumerate(p.astype("float64")):
        rng = np.random.default_rng([5183, g, j])
        u = drift.between(z[:-1], z[1:])
        d = np.linalg.norm(u[:, :2], axis=1).cumsum()
        strength = 0.07 * np.sin(2 * np.pi * d / 37 + rng.uniform(0, 2 * np.pi))
        u[:, :2] *= 1 + strength[:, None]
        paths.append(np.vstack([np.zeros(3), W.optics.integrate(torch.from_numpy(u)).numpy()]))
    return np.stack(paths).astype("float32")


def grade(groups, fresh=False):
    # Keep both density fits and add the independently crossed one.
    purpose = "future_faults" if fresh else "component_faults"
    fn = replacement(
        F.run,
        [
            ('for key in ("trusted", *I.NAMES):', 'for key in ("trusted", *I.NAMES,"crossed"):'),
            ("if condition in W.CONDITIONS:", "if not fresh and condition in W.CONDITIONS:"),
            ('"faults.json"', f'"{purpose}.json"'),
        ],
        TEST=groups,
        KINDS=(*F.KINDS, "smooth_slip"),
        fresh=fresh,
        models=modelset,
        summarize=replacement(
            F.summarize,
            [
                (
                    '["raw", "trusted", "body", "view", "joint"]',
                    '["raw", "trusted", "body", "view", "joint","crossed"]',
                )
            ],
        ),
    )
    # New smooth fault uses the exact same scoring path. The original derivative stays unchanged.
    with patch.object(F, "damage", newfault):
        fn()


original_fault = F.damage


def newfault(p, g, kind):
    return more(p, g, kind) if kind == "smooth_slip" else original_fault(p, g, kind)


def prepare_further():
    with patch.object(X, "GROUPS", FURTHER):
        X.make()
    with patch.object(D, "ALLOWED", (*D.ALLOWED, *FURTHER)):
        for g in FURTHER:
            assert X.D.manifest("artifacts/maze_v2")["shards"][g]["split"] == "probe"
            D.build(g)


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        if mode == "prepare":
            prepare()
        elif mode == "train":
            train()
        elif mode == "faults":
            grade(F.TEST)
        elif mode == "prepare_further":
            prepare_further()
        elif mode == "confirm":
            with patch.object(D, "ALLOWED", (*D.ALLOWED, *FURTHER)):
                grade(FURTHER, True)
        else:
            score_earlier(mode)
