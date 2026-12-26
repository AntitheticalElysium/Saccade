"""Replay the published repeat opportunity definition and check it against actual achievement and inventory fields."""

from design import SOURCE
from paired import dump, np

names = ["drink", "eat", "wake", "sapling", "wood", "stone", "coal", "iron", "diamond"]
columns = [4, [2, 11], 15, 3, 0, 9, 17, 18, 19]
items = [5, 0, 1, 2, 3, 4]


def main():
    data = {}
    for g in [*range(86), *range(89, 95)]:
        key = "train" if g < 86 else "dev"
        if key not in data:
            data[key] = {}
        with np.load(SOURCE / f"batch-{g:06d}.npz") as z:
            n = z["ep_T"]
            start = np.r_[0, (n + 1).cumsum()]
            body = z["s_body"]
            bag = z["s_inv"]
            sleep = z["s_sleep"]
            ach = z["s_ach"]
            life = z["ep_life"]
            world = z["ep_world"]
        seen = set()
        for i, l in enumerate(n):
            a, b = start[i], start[i + 1]
            gains = [
                np.diff(body[a:b, 2]) > 0,
                np.diff(body[a:b, 1]) > 0,
                sleep[a : b - 1] & ~sleep[a + 1 : b],
                *[np.diff(bag[a:b, v]) > 0 for v in items],
            ]
            for j, m in enumerate(gains):
                t = np.nonzero(m)[0]
                if not len(t):
                    continue
                gkey = (world[i], j)
                old = t > t[0] + 64
                actual = np.atleast_1d(columns[j])
                before = ach[a + t][:, actual].any(1)
                triggered = ((~ach[a + t][:, actual]) & ach[a + t + 1][:, actual]).any(1)
                visible = (bag[a + t, items[j - 3]] > 0) if j >= 3 else np.zeros_like(before)
                res = data[key].setdefault(names[j], {})
                for fld, size in dict(
                    repeat=old.sum(),
                    later=(old & (life[i] > 0)).sum(),
                    other_life=int(gkey in seen),
                    first=int(gkey not in seen),
                    first_paid=triggered[0],
                    old_and_visible=(old & visible).sum(),
                    earlier_in_life=(old & before).sum(),
                    repeat_newly_paid=(old & triggered).sum(),
                    repeating_recently=(old & (np.diff(t, prepend=-100) < 65)).sum(),
                    not_current_or_recent=(old & ~visible & (np.diff(t, prepend=-100) > 64)).sum(),
                ).items():
                    res[fld] = res.get(fld, 0) + int(size)
                seen.add(gkey)
        if g % 20 == 0:
            print("stream", g, flush=True)
    for k, v in data.items():
        v["all"] = {j: sum(u[j] for u in v.values()) for j in v["wake"]}
        print(k, v["all"], v["wake"])
    dump("demand", data)


if __name__ == "__main__":
    main()
