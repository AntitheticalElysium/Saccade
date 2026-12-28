"""Constant decoder learned on the separate initial 24 DEV worlds. Each replication world has equal weight."""

import numpy as np, json, math, sys, hashlib
from hint_cases import DATA, ROOT, FILE
from survey import turn


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1.0e-12)


def table():
    q = json.loads(FILE.read_text())["cases"]
    records = []
    stats = set()
    for key, design in q.items():
        path = DATA / "answers" / f"{key}.npz"
        with np.load(path) as f:
            stats.add(str(f["source"]))
            if "t" not in f:
                continue
            r = dict(f)
        assert int(r["group"]) == design["group"] and int(r["j"]) == design["slot"]
        assert (r["t"] - r["last"] >= 65).all() and (r["t"] - r["last_change"] >= 65).all()
        r["id"] = key
        records.append(r)
    assert len(stats) == 1
    checks = json.loads(stats.pop())
    for k, path in [
        ("trace_swap.py", ROOT / "trace_swap.py"),
        ("ridge.npz", DATA / "ridge.npz"),
        ("hint_cases.json", FILE),
    ]:
        assert checks[k] == hashlib.sha256(path.read_bytes()).hexdigest()
    return records


def score(records):
    size = len(records)
    lens = [len(r["t"]) for r in records]
    games = np.repeat(np.arange(size), lens)
    random = np.random.default_rng(7694)
    bag = random.integers(size, size=(10000, size))
    signs = random.choice([-1, 1], size=(9999, size))
    allcases = games >= 0

    def stats(y, mask=allcases, randomization=False):
        z = np.asarray(y, dtype=np.float64)
        weights = np.bincount(games[mask], minlength=size)
        present = weights > 0
        if not present.any():
            return {}
        means = np.bincount(games[mask], weights=z[mask], minlength=size)[present] / weights[present]
        ix = (
            bag
            if len(means) == size
            else np.random.default_rng(167).integers(len(means), size=(10000, len(means)))
        )
        out = dict(
            walks=len(means),
            n=int(mask.sum()),
            equal=[float(means.mean()), *np.quantile(means[ix].mean(1), [0.025, 0.975]).tolist()],
            events=float(z[mask].mean()),
        )
        if randomization:
            p = (means - 0.5).mean()
            random_scores = (signs[:, present] * (means - 0.5)).mean(1)
            out.update(
                p=float(((random_scores >= p - 1.0e-12).sum() + 1) / 10000), wins=int((means > 0.5).sum())
            )
        return out

    data = lambda name, axis=0: np.concatenate([r[name] for r in records], axis)
    questions = []
    initial = []
    first = []
    offset = 0
    for r, count in zip(records, lens):
        n = np.zeros((count, 6, 2))
        delta = unit(r["bearings"][:, 0] - r["bearings"][:, 1])
        n[:, r["i"]] = delta
        n[:, r["l"]] = -delta
        questions.append(n)
        initial.append(turn(r["orientation"][:, None], n))
        # Earliest query during this same uninterrupted period with no appearance.
        first.extend(
            [
                offset + int(np.where((r["last"] == q) & (r["last_change"] == s))[0][0])
                for q, s in zip(r["last"], r["last_change"])
            ]
        )
        offset += count
    first = np.array(first)
    q = unit(
        np.stack([np.concatenate(questions), np.concatenate(initial)], axis=1).reshape(len(games), 2, 12)
    )
    assert np.all((data("t") - data("t")[first]) >= 0)
    turn_change = (q[:, 0] * q[first, 0]).sum(-1)
    moved = turn_change <= 0.5
    hit = lambda m: (m > 1.0e-12).astype(float) + 0.5 * (abs(m) <= 1.0e-12)

    def one(m, mask=allcases):
        return dict(answer=stats(hit(m), mask, True), effect=stats(m, mask))

    def single(a, b):
        return dict(
            **one(a - b), each=stats(0.5 * (hit(a) + hit(-b))), both=stats((a > 1.0e-12) & (b < -1.0e-12))
        )

    out = dict(
        questions=int(sum(lens)),
        walks=size,
        groups=[r["id"] for r in records],
        longest_replay_gap=max(float(r["s5_identity"]) for r in records),
    )
    output = {}
    for key in ["s5_mat", "s5_unrounded", "s5_out", "s5_nothing", "s2_mat", "s2_unrounded", "s2_out"]:
        a, b = data(key, 1)
        scores = np.stack([((s * q).sum(-1)) for s in [a, b]])
        output[key] = dict(body=single(*scores[:, :, 0]), initial=single(*scores[:, :, 1]))
        response = a - b
        now = (response[:, 0] * q[:, 0]).sum(-1)
        lock = (response[first, 0] * q[:, 0]).sum(-1)
        output[key].update(
            views_changed=one(now, moved),
            hold=one(lock, moved),
            larger_turn=stats(hit(now) - hit(lock), moved),
            all_hold=stats(hit(now) - hit(lock)),
            oldest=one(now, (data("t") - data("last_change")) >= 128),
        )
        if key == "s5_mat":
            primary = now
            output[key].update(
                by_set={
                    k: one(now, condition)
                    for k, condition in [
                        ("ordinary", np.array([int(r["group"]) for r in records])[games] >= 132),
                        ("turns", np.array([int(r["group"]) for r in records])[games] < 132),
                        ("large", np.array([int((r["group"] + r["j"]) % 2) for r in records])[games] > 0),
                        ("small", np.array([int((r["group"] + r["j"]) % 2) for r in records])[games] == 0),
                    ]
                }
            )
        if key == "s2_mat":
            out["mature_minus_early"] = stats(hit(primary) - hit(now))
        if key == "s5_nothing":
            out["full_minus_no_retrieval"] = stats(hit(primary) - hit(now))
    out["scores"] = output
    cube = data("s5_cross", 1)
    result = (cube * q[None, :, 0]).sum(-1)
    assert np.allclose(cube[0], data("s5_unrounded", 1)[0, :, 0])
    assert np.allclose(cube[7], data("s5_unrounded", 1)[1, :, 0])
    effects = []
    contributions = out["contributions"] = {}
    for variable, flag in (("start", 1), ("archive", 2), ("tokens", 4)):
        credit = 0
        for before in range(8):
            if before & flag:
                continue
            sz = before.bit_count()
            coeff = math.factorial(sz) * math.factorial(2 - sz) / 6
            credit += coeff * (result[before] - result[before | flag])
        effects.append(credit)
        contributions[variable] = dict(
            only=one(result[0] - result[flag]),
            all_orders=stats(credit),
            relative_change=stats(np.linalg.norm(cube[0] - cube[flag], axis=1)),
        )
    assert np.max(abs(np.sum(effects, axis=0) - (result[0] - result[7]))) < 1.0e-9
    for k, r in output.items():
        print(k, r["body"]["answer"], "one history", round(r["body"]["each"]["equal"][0], 4), flush=True)
    return out


if __name__ == "__main__":
    report = score(table())
    (ROOT / "trace_repeat.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
