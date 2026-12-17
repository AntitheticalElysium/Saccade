"""Exposure at the source, not the target. No hidden quantity is used by a learner."""

from collections import defaultdict
from pathlib import Path
import numpy as np
from importlib import import_module
import json

ROOT = Path(__file__).resolve().parent
C = import_module("artifacts.experiments.20261217_revision_design.census")
PRIOR = dict(np.load(C.ROOT / "counts.npz"))
D = np.arange(63)
ADJ = np.array([22, 30, 32, 40])
NAMES = "world site slot t ret truth old action aimed changed passive day maxlight target single multiple_lives".split()


def samples(args, light, game):
    pos, packed, face, act, dead, sleep, *_ = args
    pos = pos.astype(int)
    mask = (packed > 1) & (packed < 32)
    mask[:, 31] = False
    t, c = np.where(mask)
    ids = (pos[t] + C.OFF[c]) @ [64, 1]
    order = np.argsort(ids, kind="stable")
    t, c, ids = t[order], c[order], ids[order]
    life = np.r_[0, dead[: len(pos) - 1].cumsum()]
    b = packed[t, c]
    j = np.arange(len(t))
    same = np.r_[False, np.diff(ids) == 0]
    gaps = t - np.roll(t, 1)
    changed = same & (b != np.roll(b, 1))
    begin = np.maximum.accumulate(np.where(changed | ~same, j, 0))
    archive = same & (gaps > 8) & ~changed
    w = j[archive & changed[begin]]
    q = w[np.r_[True, begin[w[1:]] != begin[w[:-1]]]] if len(w) else w
    # Stable control = last clear sighting before an archived return at a site with no known prior change.
    clean = j[archive & ~changed[begin]]

    def tab(source, ret):
        adjacent = (gaps[source] == 1) & (life[t[source]] == life[t[source] - 1])
        s = source[adjacent]
        r = ret[adjacent]
        when = t[s]
        a = act[when - 1]
        aimed = np.isin(a, C.ACTIONS) & ~sleep[when - 1] & ((face[when - 1].astype(int) @ [64, 1]) == ids[s])
        external = ((b[s - 1] == 15) & (b[s] == 16)) | (np.isin(b[s - 1], [11, 12]) & (b[s] == 7))
        passive = external & ~np.isin(a, C.ACTIONS)
        # Only the changed sources can be earlier than the last clear view. The next archive is excluded.
        brightest = light[when].copy()
        for j0 in np.flatnonzero(s + 1 != r):
            brightest[j0] = light[t[s[j0] : r[j0]]].max()
        return np.stack(
            [
                np.full_like(s, game),
                ids[s],
                c[s],
                when,
                t[r],
                b[s],
                b[s - 1],
                a,
                aimed,
                changed[s],
                passive,
                light[when],
                brightest,
                light[t[r]],
                s + 1 == r,
                life[when] != life[t[r]],
            ],
            axis=1,
        ).astype(np.float32)

    z = tab(begin[q], q)
    control = tab(clean - 1, clean)
    assert np.all(z[:, 9] == 1) and not control[:, 9].any()
    return np.vstack([z, control]), len(w), len(q), len(z), int(z[:, 10].sum())


def collect():
    label = np.load("artifacts/eda/s0/s0_dev_labels.npz")
    start = np.r_[0, (label["ep_T"] + 1).cumsum()]
    glow = label["s_light"]
    for mode in ["dev", "origin", "yield"]:
        for i in range(1 if mode == "dev" else 4):
            key = mode if mode == "dev" else mode + str(i)
            path = ROOT / "run" / (key + ".npy")
            if path.exists():
                continue
            if mode != "dev":
                s = np.load(C.OLD / (mode + "_" + str(i) + "_" + str(int(mode == "yield")) + "_1.npz"))[
                    "light"
                ]
            rows = []
            data = (x for _, x in C.dev()) if mode == "dev" else C.persistent(mode, i)
            for k, args in enumerate(data):
                light = glow[start[k] : start[k + 1]] if mode == "dev" else s[:, k]
                vals, *totals = samples(args, light, 128 * i + k)
                prior = dict(zip(PRIOR[key + "_names"], PRIOR[key + "_counts"][k]))
                assert totals == [
                    prior[n] for n in ["witnessed", "events", "immediate_unique", "passive_unique"]
                ], (key, k, totals)
                rows.append(vals)
            data = np.vstack(rows)
            np.save(path, data)
            print(key, len(data), flush=True)


def join(mode):
    tags = [mode] if mode == "dev" else [mode + str(i) for i in range(4)]
    for tag in tags:
        yield np.load(ROOT / "run" / f"{tag}.npy", mmap_mode="r")


def summary(mode):
    out = {}
    # Support per stratum. A four-way matched set needs one new and one confirming sighting
    # in both lighting conditions. Agreement is exact on all specified fields.
    for threshold in [0.5, 0.2]:
        hist = defaultdict(lambda: np.zeros((2, 2), int))
        sizes = defaultdict(int)
        for frame in join(mode):
            y = dict(zip(NAMES, frame.T))
            c = y["changed"].astype(int)
            dark = y["day"] < threshold
            good = y["day"] >= 0.5
            one = y["single"] > 0
            d = dark.astype(int)
            bright = y["target"] >= 0.5
            adj = np.isin(y["slot"], ADJ)
            for part, keep in [
                ("all", c > 0),
                ("aimed", y["aimed"] > 0),
                ("passive", y["passive"] > 0),
                ("other_slot", ~adj),
            ]:
                keep &= c > 0
                for name, m in [
                    ("n", keep),
                    ("bright", keep & good),
                    ("dark", keep & dark),
                    ("dark_next_bright", keep & dark & bright),
                    ("all_dark", keep & (y["maxlight"] < threshold)),
                    ("all_dark_next_bright", keep & (y["maxlight"] < threshold) & bright),
                    ("single_dark", keep & dark & one),
                    ("single_dark_next_bright", keep & dark & one & bright),
                ]:
                    sizes[part + "_" + name] += int(m.sum())
            terrain = y["old"].astype(int)
            act = terrain * 17 + y["action"].astype(int)
            slot = (act * 2 + y["aimed"].astype(int)) * 63 + y["slot"].astype(int)
            # Global matching keys fit in 64 bits. World grouping never crosses players.
            for match, unit in [
                ("prior", terrain),
                ("command", act),
                ("command_aim_slot", slot),
                ("slot_world", slot * 2048 + y["world"].astype(int)),
            ]:
                h = unit * 4 + c * 2 + d
                for cut, cond in [
                    ("all", (good | dark)),
                    ("bright_target", (good | dark) & bright),
                    ("no_brighter", (good | (y["maxlight"] < threshold)) & bright),
                    ("single", (good | dark) & one),
                    ("single_bright_target", (good | dark) & one & bright),
                ]:
                    for sig, n in zip(*np.unique(h[cond], return_counts=True)):
                        hist[(match, cut, int(sig) // 4)][int(sig) % 4 // 2, int(sig) % 2] += n
        counts = defaultdict(int)
        for (match, cut, _), z in hist.items():
            counts[match + "_" + cut] += int(z.min())
        out[str(threshold)] = dict(sizes=dict(sizes), matched=dict(counts))
    return out


if __name__ == "__main__":
    collect()
    for mode in ["dev", "origin", "yield"]:
        out = summary(mode)
        (ROOT / (mode + ".json")).write_text(json.dumps(out, indent=2) + "\n")
        print(mode, out["0.2"]["sizes"], flush=True)
