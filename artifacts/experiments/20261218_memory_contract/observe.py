"""Is the source actually hard to read? Stored **real** AP1 periphery, no dreamed images."""

import json
import numpy as np
import torch
from importlib import import_module
from support import ROOT, NAMES, ADJ, C

prev = import_module("artifacts.experiments.20261217_phase1_evidence.common")
sensor = import_module("artifacts.experiments.20261217_phase1_evidence.capture")


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    r = prev.reader("cpu")
    raw = np.load(ROOT / "run/dev.npy")
    columns = dict(zip(NAMES, raw.T))
    s0 = np.load("artifacts/eda/s0/s0_dev_labels.npz")
    light = s0["s_light"]
    offset = np.r_[0, (s0["ep_T"] + 1).cumsum()]
    stats = []
    used = 0
    keep = []
    for e, (_, args) in enumerate(C.dev()):
        path = prev.RUN / f"encoded_{e:04d}.pt"
        if not path.exists():
            continue
        used += 1
        p = sensor.restore(path)
        frames = args[1]
        assert len(p["p"]) == len(frames)

        def query(t, c):
            u = torch.tensor(t.copy(), dtype=torch.long)
            v = torch.tensor(c.copy(), dtype=torch.long)
            rows = torch.cat((p["p"][u, v], p["v"][u]), dim=1)
            return r(rows)["terr"].argmax(-1).numpy()

        # Deterministic 1/16 sample of whole frames for a general reference.
        a = np.arange(e % 16, len(frames), 16)
        b = frames[a]
        t, c = np.where((b > 1) & (b < 32) & (np.arange(63) != 31))
        t = a[t]
        pred = query(t, c)
        stats.append(np.stack([light[offset[e] + t], c, frames[t, c], pred], axis=-1))
        sample = columns["world"] == e
        if not sample.any():
            continue
        d = {k: v[sample].astype(int) for k, v in columns.items()}
        u, v = d["t"], d["slot"]
        ret = d["ret"]
        rel = C.OFF[v] + args[0][u].astype(int) - args[0][ret]
        slot = 31 + rel @ [9, 1]
        assert (frames[ret, slot] == d["truth"]).all()
        keep.append(np.column_stack((raw[sample], query(u, v), query(ret, slot), slot)))
    a = np.vstack(keep)
    d = dict(zip(NAMES + ["src", "test", "to_slot"], a.T))
    background = np.vstack(stats)
    result = dict(games=used)
    for which in ["reference", "changed_source", "confirmation_source", "changed_test"]:
        if which == "reference":
            lum, c, y, pred = background.T
            valid = np.ones(len(y), bool)
        else:
            end = which.endswith("test")
            valid = d["changed"] == int(which != "confirmation_source")
            lum, c, y, pred = (
                d["target" if end else "day"],
                d["to_slot" if end else "slot"],
                d["truth"],
                d["test" if end else "src"],
            )
        # Exact pre-tint spatial mask in the public seven-pixel renderer.
        x, z = np.meshgrid(np.linspace(-1, 1, 49), np.linspace(-1, 1, 63))
        texture = (1 - np.exp(-0.5 * (x * x + z * z) / 0.5**2)).T.reshape(7, 7, 9, 7).mean((1, 3)).flatten()
        ratios = texture[c.astype(int)] * np.maximum(0, 1 - 2 * lum)
        res = {}
        for k, m in [("day", lum >= 0.5), ("night", lum < 0.5), ("dark", lum < 0.2), ("all", lum >= 0)]:
            for loc, pos in [("all", c >= 0), ("near", np.isin(c, ADJ)), ("else", ~np.isin(c, ADJ))]:
                w = valid & m & pos
                if w.any():
                    res[k + "_" + loc] = [int(w.sum()), int((pred[w] != y[w]).sum()), float(ratios[w].mean())]
        result[which] = res
    a = dict(np.load(prev.ROOT / "paired.npz"))
    rows = np.flatnonzero(a["changed_second"] == 0)
    result["panel"] = {}
    for k, z in [("target", "t"), ("witness", "boundary"), ("last", "last")]:
        lum = light[offset[a["changed_episode"][rows]] + a["changed_" + z][rows]]
        mask = lum < 0.2
        item = dict(dark=int(mask.sum()))
        if k != "witness":
            item["wrong"] = int(
                (
                    a["changed_probe_" + ("actual" if k == "target" else "last_sensor")][rows[mask]]
                    != a["changed_truth"][rows[mask]]
                ).sum()
            )
        result["panel"][k] = item
    (ROOT / "sensed.json").write_text(json.dumps(result, indent=1) + "\n")
    print(used, result["panel"], result["changed_source"])


if __name__ == "__main__":
    run()
