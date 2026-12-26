"""Recreate the actual maze goal curriculum from the random seeds and the stored visits. Read the first pilot phase only."""

import numpy as np
from saved import BASE, read
from paired import D, dump, json
from experience import get_asked
from logs import directory, records


def plan():
    path = directory("maze", False)
    nsteps = min(5000, max(v["update"] for v in records(path / "log.jsonl")))
    cols = np.dtype([("episode", "<i8"), ("time", "<i4"), ("window", "u1"), ("probability", "<f4")])
    active = nsteps * 1024
    info = np.memmap(path / "predictive_gaze.bin", dtype=cols, mode="r", shape=(active,))
    np.testing.assert_array_equal(info["time"][:1024].reshape(16, 64), np.tile(np.arange(64), (16, 1)))
    # All episodes have 1,001 observations. The only calls to this generator are visit permutations and uniform looks.
    # Identify first frame of a new permutation when slot 0 advances to visit 2,881.
    transition = (2880 // 16) * 1001
    at = min(active, (transition // 64) * 1024 + transition % 64)
    rng = np.random.default_rng(1)
    episode_index = []
    for lo, hi in ((0, at), (at, active)):
        if hi <= lo:
            continue
        episode_index.extend(rng.permutation(2880)[::-1])
        for start in range(lo, hi, 100000):
            stop = min(start + 100000, hi)
            zz = rng.integers(1, 8, (stop - start, 2))
            np.testing.assert_array_equal(info["window"][start:stop], 7 * (zz[:, 0] - 1) + zz[:, 1] - 1)
    # Independent chronology for all lanes, including every wrap.
    for u in range(0, nsteps, 100):
        v = min(nsteps, u + 100)
        t = np.arange(u * 64, v * 64)[:, None]
        lanes = np.arange(16)[None]

        def tape(name):
            return info[name][1024 * u : 1024 * v].reshape(-1, 16, 64).transpose(0, 2, 1).reshape(-1, 16)

        assert np.all(tape("time") == t % 1001)
        assert np.all(tape("episode") // 4096 == 1 + (t // 1001) * 16 + lanes)
    return nsteps, episode_index


def measure():
    nsteps, episodes = plan()
    allfacts = read(BASE / "20261224_maze_motor/facts.pt")
    steps = nsteps * 64
    rng = np.random.default_rng([1, 1])
    draw = get_asked()
    output = {}
    seen = {}
    tags = []
    for visit, index in enumerate(episodes):
        lane = visit % 16
        begin = visit // 16 * 1001
        if begin >= steps:
            break
        g, j = int(index) // 24 + 10, int(index) % 24
        f = allfacts[f"maze-v2:{g}:{j}"]
        cnt = int((f["teach"] < 6).any(0).sum())
        assert cnt in (3, 6)
        order, reward = draw(f["touched"], cnt, rng.integers(cnt), rng)
        if lane % 8 >= 4:
            continue
        L = min(steps - begin, 1000)
        t = np.arange(L)
        chosen = order[:L]
        label = f["teach"][t, chosen]
        valid = label < 6
        tags.append((index, lane, g, j, begin, L, valid.sum()))
        hist = seen.get(index)
        seen[index] = chosen.copy()
        again = np.zeros(L, bool) if hist is None else (chosen != hist[:L])
        switch = (
            np.zeros(L, bool)
            if hist is None
            else (f["teach"][t, hist[:L]] != label) & (f["teach"][t, hist[:L]] < 6)
        )
        credit = np.where(reward[1:, None] > 0, np.eye(cnt)[order[:-1]], 0).astype(bool)
        earned = np.vstack([np.zeros((1, cnt), bool), credit.cumsum(0) > 0])
        for policy, target in (("redrawn", chosen), ("original", f["goal"][:L].astype(int))):
            if policy == "original":
                paid = (f["touched"][:L] >> target) & 1
                grant = np.vstack([np.zeros((1, cnt), bool), (np.eye(cnt)[target] * paid[:, None]).cumsum(0) > 0])
            else:
                paid = reward[1 : L + 1]
                grant = earned
            history = grant[t, target] > 0
            visible = f["shown"][t, target] > 0
            noticed = f["noticed"][t, target] > 0
            goal_ago = (
                t - np.maximum.accumulate(np.where(f["shown"][:L] > 0, t[:, None], -20000), axis=0)[t, target]
            )
            for phase, when in (
                ("all", np.ones(L, bool)),
                ("early", begin + t < 160000),
                ("late", begin + t >= 160000),
            ):
                stat = output.setdefault(f"{policy}_{phase}_{cnt}", {})
                v = when & (f["teach"][t, target] < 6)
                hidden = v & noticed & ~visible
                far = hidden & (goal_ago >= 65)
                measured = dict(
                    steps=when.sum(),
                    valid=v.sum(),
                    shown=(v & visible).sum(),
                    search=(v & ~noticed).sum(),
                    hidden=hidden.sum(),
                    far=far.sum(),
                    hidden_prior_paid=(history & hidden).sum(),
                    far_prior_paid=(history & far).sum(),
                    any_prior_paid=(history & v).sum(),
                    rewards=paid[when].sum(),
                    different_goals=(again & v).sum(),
                    different_labels=(switch & v).sum(),
                )
                for k, x in measured.items():
                    stat[k] = stat.get(k, 0) + int(x)
    report = dict(nsteps=nsteps, visits=len(tags), unique=len(seen), choices=output)
    path = directory("maze", False)
    total = sum(r.get("motor_lessons", 0) for r in records(path / "log.jsonl") if r["update"] <= nsteps)
    assert total == sum(row[-1] for row in tags), (total, sum(row[-1] for row in tags))
    report["actual_lessons"] = total
    for k, row in output.items():
        if row["steps"] and "_early_" not in k:
            print(
                k,
                row["valid"],
                row["rewards"],
                row["hidden"],
                row["hidden_prior_paid"],
                row["far"],
                row["far_prior_paid"],
            )
    print(nsteps, len(seen), len(tags), total)
    dump("exposure", report)
    np.savez_compressed(D / "observed_streams.npz", visits=tags)


if __name__ == "__main__":
    measure()
