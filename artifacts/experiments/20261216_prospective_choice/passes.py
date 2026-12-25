"""Recover per-opportunity transitions hidden by marginal pass-wise recalls."""

from importlib import import_module
from .lab import np, S, read, write, save, data, measure, WD, OUT
import sys

A = import_module("artifacts.experiments.20261216_world_diagnostics.creatures_gpu")


def run():
    rows = []
    got = []
    fun = A.kinds
    get = A.opportunities

    def opportunities(L):
        z = get(L)
        rows.extend(z)
        return z

    def record(*args):
        z = fun(*args)
        got.append(z)
        return z

    A.opportunities = opportunities
    A.kinds = record
    A.HERE = OUT
    try:
        A.main()
    finally:
        A.opportunities = get
        A.kinds = fun
    assert len(got) == 9
    q = np.asarray(rows, int)
    save("captures", rows=q, labels=np.stack(got))
    report()


def report(remove=False):
    z = data("captures")
    q = z["rows"]
    e, t, k, r, c, night = q.T
    arr = z["labels"]
    baseline = read(WD / "creatures_gpu.json")
    j = np.unique(q[:, :2], axis=0, return_inverse=True)[1].reshape(-1)
    ix = 31 + 9 * r + c
    hood = ix[:, None] + np.array([-10, -9, -8, -1, 0, 1, 8, 9, 10])
    center = (arr[:, j[k == 0], 31] > 0).sum(1)
    if remove:
        arr[:, :, 31] = 0
    got = arr[:, j[:, None], hood]
    hit = np.where(k[None, :, None] > 0, got == k[None, :, None], got > 0).any(-1).T
    assert np.array_equal(hit[:, 0], hit[:, 5])
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    start = np.r_[0, (L["ep_T"].astype(int) + 1).cumsum()[:-1]]
    s = start[e] + t
    true = np.zeros(len(q), bool)
    same_slot = true.copy()
    for name, n in A.KIND_ID.items():
        rel = L["s_" + name + "_p"][s] - L["s_pos"][s, None]
        old = L["s_" + name + "_p"][s - 1] - L["s_pos"][s - 1, None]
        active = L["s_" + name + "_m"][s]
        prior = L["s_" + name + "_m"][s - 1] & (np.abs(old) <= [3, 4]).all(-1)
        indices = (abs(rel - q[:, None, 3:5]) <= 1).all(-1) & active
        true[k == n] = indices.any(1)[k == n]
        same_slot[k == n] = (indices & prior).any(1)[k == n]
    rows = {}
    mx = 0.0
    groups = dict(A.KIND_ID, none=0)
    columns = [
        "final",
        "real",
        "pass 1",
        "pass 2",
        "pass 3",
        "pass 4",
        "real noised to 0.25",
        "real noised to 0.5",
        "real noised to 0.75",
    ]
    for name, n in groups.items():
        for light, mask in [
            ("all", k == n),
            ("day", (k == n) & (night == 0)),
            ("night", (k == n) & (night == 1)),
        ]:
            key = name + ": " + light
            for b, label in enumerate(columns):
                if mask.any():
                    mx = max(mx, abs(hit[mask, b].mean() - baseline[key][label]["mean"]))
            obs = hit[:, 2:6]
            m = {}
            for txt, f in [
                ("unfiltered", mask),
                ("present", mask & true),
                ("tracked", mask & same_slot),
                ("absent", mask & ~true),
            ]:
                if not f.any():
                    continue
                out = dict(
                    n=int(f.sum()),
                    counts=obs[f].sum(0),
                    real=int(hit[f, 1].sum()),
                    lost=(obs[f, :-1] & ~obs[f, 1:]).sum(0),
                    gained=(~obs[f, :-1] & obs[f, 1:]).sum(0),
                    ever_then_lost=measure(e, ~obs[:, -1], f & obs[:, :-1].any(1)),
                    present_from_real=measure(e, hit[:, 8], f, hit[:, 1]),
                    last=measure(e, obs[:, -1], f),
                    first=measure(e, obs[:, 0], f),
                    lost_from_real=measure(e, ~hit[:, 8], f & hit[:, 1]),
                )
                m[txt] = out
            rows[key] = m
            if light == "all":
                print(
                    key,
                    m["unfiltered"]["counts"],
                    m["unfiltered"]["lost"],
                    m["unfiltered"]["gained"],
                    m.get("present", {}).get("n"),
                )
    print("maximum absolute difference", mx)
    label = "center_excluded" if remove else "detection"
    save(label, q=q, hit=hit, visible=true, same_slot=same_slot)
    stats = dict(groups=rows, max_difference=mx, excluded_center_hits=center)
    if not remove:
        stats["parity"] = mx
    else:
        allscreen = (arr[:, j[k == 0], :] > 0).any(-1)
        stats["false_full_screen"] = dict(
            counts=allscreen.sum(1), paired=measure(e[k == 0], allscreen[0], y=allscreen[1])
        )
    if remove:
        edge = (np.abs(np.arange(63) // 9 - 3) == 3) | (np.abs(np.arange(63) % 9 - 4) == 4)
        stats["edge_counts"] = (arr[:, j[k == 0]][:, :, edge] > 0).any(-1).sum(1)
        stats["interior_counts"] = (arr[:, j[k == 0]][:, :, ~edge] > 0).any(-1).sum(1)
    write(label, stats)
    if not remove:
        report(True)


if __name__ == "__main__":
    report() if "--report" in sys.argv else run()
