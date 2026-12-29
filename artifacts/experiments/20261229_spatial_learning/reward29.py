"""Measure where the reward guard failed. All simulated annotations are offline only."""

from pathlib import Path
import sys, json
from functools import lru_cache
import numpy as np
from score29 import result, PANEL, RUN, HERE, fixed, selection, write, digest

RAW = PANEL.parent.parent / "raw"


@lru_cache(maxsize=1)
def truth():
    data = []
    with np.load(PANEL) as f:
        idx = {(g, j): i for i, (g, j) in enumerate(f["mazes"])}
        layer = {k: f["count_" + k].astype(int) for k in ["action", "t", "prompt", "touched", "maze"]}
    for g, j in selection("dev"):
        with np.load(RAW / f"raw-{g:05d}.npz") as r:
            action, hit, paid = [r[f"{j}_{key}"].astype(int) for key in ("action", "touched", "reward")]
        real = np.zeros(1000, bool)
        fake = real.copy()
        take = (layer["touched"] >= 0) & (layer["maze"] == idx[g, j])
        for i in np.where(take)[0]:
            when = layer["t"][i]
            obj = layer["touched"][i]
            if action[when] == layer["action"][i] and not (when and hit[when - 1] >> obj & 1):
                yes = obj == layer["prompt"][i]
                assert (paid[when] > 0) == yes
                (real if yes else fake)[when] = True
        data.append([paid > 0, hit > 0, real, fake])
    pay, touch, real, fake = np.stack(data).transpose(1, 0, 2)
    assert int(pay.sum()) == 843 and int(real.sum()) == 841 and int(fake.sum()) == 377
    time = np.broadcast_to(np.arange(1, 1001), pay.shape)
    # Time labels only describe logged mistakes. No future-dependent feature exists in the forecast.
    before = np.full(pay.shape, 2000)
    after = before.copy()
    for k in range(1, 17):
        before[:, :-k] = np.where(pay[:, k:] & (before[:, :-k] > k), k, before[:, :-k])
        after[:, k:] = np.where(pay[:, :-k] & (after[:, k:] > k), k, after[:, k:])

    return dict(
        overall=time > 0,
        paid=pay,
        zero=~pay,
        zero_touch=~pay & touch,
        zero_clear=~pay & ~touch,
        correct_first=real,
        wrong_first=fake,
        before1=~pay & (before == 1),
        after1=~pay & (after == 1),
        near=~pay & ((before <= 4) | (after <= 4)),
        elsewhere=~pay & (before > 4) & (after > 4),
        start=time < 65,
        short=time <= 256,
        middle=(time > 256) & (time <= 512),
        later=time > 512,
        edge=time % 64 == 0,
        first_after=(time % 64 == 1) & (time > 64),
        rest=(time % 64 > 1),
        small=(np.arange(96)[:, None] % 2 == np.repeat(np.arange(4) % 2, 24)[:, None]) & (time > 0),
    )


def saved(label, mode):
    data = []
    for g, j in selection("dev"):
        with np.load(RUN / "evaluation-dev" / label / f"{mode}-{g}-{j}.npz") as f:
            data.append(np.stack([f["reward"][1:], -f["likelihood"][1:]], -1))
    raw = np.stack(data)
    assert np.array_equal(raw[:, :, 0], truth()["paid"])
    assert np.isfinite(raw).all()
    return raw[:, :, 1].astype(float)


def masked(x, mask):
    return np.stack([mask.sum(1), (x * mask).sum(1)], 1)


def part(x, y, mask):
    a = result(masked(x, mask), masked(y, mask))
    return dict(n=a["cases"], new=a["left"], old=a["right"], delta=a["difference"])


def tab(x, y):
    diff = x - y
    idx = np.argsort(-diff.flatten())
    z = truth()
    total = diff.sum()
    table = {}
    for n, m in z.items():
        block = part(x, y, m)
        if total != 0:
            block["excess_share"] = diff[m].sum() / total
        table[n] = block
    table["outliers"] = dict(
        higher_than_half=[int(((v > np.log(2)) & z["zero"]).sum()) for v in (x, y)],
        missed=[int(((v > np.log(2)) & z["paid"]).sum()) for v in (x, y)],
        sum_largest=[float(diff.flatten()[idx[:k]].sum()) for k in (1, 10, 100)],
        total=total,
        leave_largest_walk=(total - diff.sum(1).max()) / 95000,
        largest_indices=[[*selection("dev")[j // 1000], int(j % 1000 + 1)] for j in idx[:10]],
    )
    return table


def breakdown(names):
    out = {}
    for m in ["clean", "good", "poor"]:
        table = out[m] = {}
        y = saved("study-parent", m)
        for name in names:
            x = saved(name, m)
            table[name] = tab(x, y)
            print(
                m,
                name,
                "all paid lost zero at contact, other zero",
                [
                    round(table[name][k]["new"], 7)
                    for k in ("overall", "paid", "zero_touch", "zero_clear")
                ],
                round(table[name]["zero"].get("excess_share", 0), 3),
                flush=True,
            )
    return out


if __name__ == "__main__":
    data = breakdown(sys.argv[2:])
    write(
        "reward_breakdown_" + sys.argv[1],
        dict(source=digest(Path(__file__)), panel=digest(PANEL), results=data),
    )
