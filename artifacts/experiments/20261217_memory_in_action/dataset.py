"""Causal replay row selection and battery loading. Labels are separated from observation features."""

from .core import RUN, OLD, np, torch, restore, cat, log, sys, write, P
from importlib import import_module
import time

OLD_CTRL = import_module(P + ".panels").CTRL
MAIN = ["p", "g", "fix", "v", "past", "b", "rec"]
HIST = ["new", "old", "first", "mean", "store"]
META = [
    "ep",
    "t",
    "panel",
    "sub",
    "act",
    "valid",
    "expert",
    "reward",
    "count",
    "new_time",
    "old_time",
    "first_time",
    "pos",
]


def pack(role):
    rows = OLD.data(role + "_panel")["rows"]
    n = len(set(rows[:, 0]))
    dict(views=0)
    idx = []
    for k in range(0, n, 4):
        file = RUN / f"views_{role}_{k:04d}.npz"
        for _ in range(500):
            if file.exists():
                break
            time.sleep(4)
        a = restore(file.stem)
        idx.append({k: a[k] for k in META})
    z = cat(idx)
    u = z["panel"] >= 0
    assert np.array_equal(np.sort(z["panel"][u]), np.arange(len(rows)))
    assert np.array_equal(rows[z["panel"][u], :2], np.stack((z["ep"][u], z["t"][u]), 1))
    assert (z["new_time"] < z["t"][:, None]).all()
    assert ((z["old_time"] < 0) | (z["old_time"] <= z["t"][:, None] - 5)).all()
    assert np.array_equal(z["count"] == 0, z["old_time"] < 0)
    assert len(set(z["ep"])) == n
    for split, ii in [("options", np.where(u)[0][z["panel"][u].argsort()]), ("actor", np.where(z["sub"])[0])]:
        for key in MAIN + META + HIST:
            fn = RUN / f"{role}_{split}_{key}.npy"
            if fn.is_file():
                continue
            tmp = fn.with_suffix(".tmp")
            if key in META:
                with tmp.open("wb") as f:
                    np.save(f, z[key][ii])
            else:
                back = np.full(len(u), -1)
                back[ii] = np.arange(len(ii))
                i = 0
                dest = None
                for k in range(0, n, 4):
                    with np.load(RUN / f"views_{role}_{k:04d}.npz") as f:
                        a = f[key]
                    if dest is None:
                        dest = np.lib.format.open_memmap(
                            tmp, mode="w+", dtype=a.dtype, shape=(len(ii), *a.shape[1:])
                        )
                    off = back[i : i + len(a)]
                    sel = off >= 0
                    dest[off[sel]] = a[sel]
                    i += len(a)
                assert i == len(u)
                del dest
            tmp.replace(fn)
        log(role, split, len(ii))
    fld = restore("camera")
    sub = z["sub"]
    valid = z["expert"] & z["valid"] & sub[:, None]
    count = dict(
        games=n,
        all=int(len(sub)),
        panel=int(u.sum()),
        actor=int(sub.sum()),
        expert=int(valid[:, 0].sum()),
        targets=int(valid.sum()),
        positions=len(fld["delta"]),
    )
    write("data_" + role, count)


def arr(role, split, k):
    return np.load(RUN / f"{role}_{split}_{k}.npy", mmap_mode="c")


def dataset(role, split="options", limit=None):
    return {k: torch.from_numpy(arr(role, split, k)[:limit]) for k in MAIN + META + HIST}


def branch(role, task, read_truth=True):
    length = 5 if task in ("old", "p") else 7 if task in ("q", "autoregressive", "scramble") else int(task)
    if task == "old":
        rows = OLD.data(role + "_panel")["rows"]
        pred = np.broadcast_to(OLD_CTRL[None], (len(rows), *OLD_CTRL.shape)).copy()
        ix = np.arange(len(rows))
        p = OLD.OUT
        glob = f"game_{role}_????.npz"
    else:
        z = restore(f"{role}{task}_plans")
        rows, ix, pred = z["rows"], z["index"], z["plans"]
        p = RUN
        glob = f"engine_{role}{task}_????.npz"
    out = dict(plans=pred, index=ix, rows=rows)
    if read_truth:
        block = cat([dict(np.load(f)) for f in sorted(p.glob(glob))])
        if task == "old":
            block = dict(id=block["index"], delta=block["steps"], reward=block["reward"], end=block["dead"])
        assert np.array_equal(block["id"], np.arange(len(rows)))
        live = (block["end"].cumsum(3) - block["end"]) == 0
        r = block["reward"] * live
        code = restore("camera")["steps"]
        step = (block["delta"][..., None, :] == code).all(-1)
        assert step.any(-1).all()
        out.update(
            live=live.mean(2),
            step=(step * live[..., None]).mean(2),
            r=r.mean(2),
            total=(r * 0.997 ** np.arange(length)).sum(-1).mean(2),
            bonus=(r > 0.49).sum(3).mean(2),
            penalty=np.minimum(r, 0).sum(3).mean(2),
            death=block["end"].any(3).mean(2),
        )
    return {
        k: torch.tensor(v, dtype=torch.long if k in ("index", "rows", "plans") else torch.float32)
        for k, v in out.items()
    }


if __name__ == "__main__":
    for s in sys.argv[1:]:
        pack(s)
