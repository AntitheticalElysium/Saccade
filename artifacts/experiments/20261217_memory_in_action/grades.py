"""Per-episode paired readout metrics on real outcomes. No gradient or selection on DEV."""

from .core import np, OLD, measure, restore, read, write, sys, log
from .dataset import branch, dataset
from .motor import ARMS


def metrics(p, z):
    j = p.argmax(-1)

    def choose(v):
        return v[np.arange(len(v)), j]

    y = z["total"]
    gap = y.max(-1) - choose(y)
    rel = p - p.mean(2, keepdims=True) - (y - y.mean(1, keepdims=True))[None]
    return dict(
        value=choose(y),
        regret=gap,
        optimal=(gap < 1e-6).astype(float),
        death=choose(z["death"]),
        last=choose(z["r"][:, :, -1]),
        early=choose(y - 0.997 ** (z["r"].shape[2] - 1) * z["r"][:, :, -1]),
        penalty=choose(z["penalty"]),
        rmse=(rel**2).mean(-1),
        bonus=choose(z["bonus"]),
    )


def choice(task, tag, names):
    select = read("selection_" + task)
    winner = select["winner"]
    ref = select["visible"]
    z = {k: v.numpy() for k, v in branch("dev", tag).items()}
    ep, t, group = z["rows"].T
    ordinary = group == 0
    previous = OLD.data("dev_scores")
    np.testing.assert_array_equal(previous["rows"][z["index"]], z["rows"])
    scored = {k: restore(f"pred_{task}_{tag}_{k}") for k in names}
    full = {k: metrics(raw["full"], z) for k, raw in scored.items()}
    if tag == "old":
        np.testing.assert_allclose(z["total"], previous["total"], atol=2e-6)
        full.update(
            {"legacy_" + k: metrics(previous[k], z) for k in ("visible", "current", "address", "query")}
        )
        full.update(
            {
                "aligned_" + k: metrics(v, z)
                for k, v in OLD.data("reprojected").items()
                if k in ("sight", "store")
            }
        )
    cases = dict(
        all=ordinary,
        extra=group == 1,
        day=ordinary & (t < 128),
        later=ordinary & (t >= 148),
        differ=ordinary & (np.ptp(z["total"], 1) > 1e-6),
    )
    status = {}
    for k, v in full.items():
        row = {}
        for which, m in cases.items():
            if not m.any():
                continue
            row[which] = {
                q: measure(ep, arr.mean(0), m, full[ref][q].mean(0))
                for q, arr in v.items()
                if which == "all" or q == "value"
            }
        row["seeds"] = v["value"][:, ordinary].mean(1)
        status[k] = row
        log(tag, k, round(row["all"]["value"]["mean"], 5), round(row["all"]["value"]["difference"], 5))
    pairs = [
        (winner, ref),
        ("store", "sight"),
        ("old", "store"),
        ("new", "old"),
        ("first", "old"),
        ("mean", "old"),
        ("store", "store:parallel"),
        ("store", "store:none"),
        ("store:forecast", "store"),
        ("store:forecast", "store:forecast_detach"),
        ("store:forecast", "sight:forecast"),
        (winner, "legacy_address"),
        ("store", "aligned_store"),
    ]
    detailed = {}
    for x, y in pairs:
        if x not in full or y not in full:
            continue
        a = full[x]
        b = full[y]
        detailed[x + "__" + y] = {k: measure(ep, v.mean(0), ordinary, b[k].mean(0)) for k, v in a.items()}
    ablate = {}
    for name, r in scored.items():
        base = full[name]["value"]
        out = {}
        for k in ["empty", "wrong", "screen", "hidden", "swap", "blank"]:
            if k in r:
                out[k] = measure(ep, base.mean(0), ordinary, metrics(r[k], z)["value"].mean(0))
        ablate[name] = out
    upper = measure(ep, z["total"].max(1), ordinary, z["total"].mean(1))
    write(
        f"options_{task}_{tag}",
        dict(visible=ref, selected=winner, trials=status, pairs=detailed, ablate=ablate, oracle=upper),
    )


def motor():
    d = dataset("dev", "actor")
    e = d["ep"].numpy()
    t = d["t"].numpy()
    y = d["act"].numpy()
    mask = d["expert"].numpy()
    now = mask[:, 0]
    past = d["old_time"].numpy()
    q = restore("camera")
    on = np.isin(q["delta"] @ [64, 1], q["offset"] @ [64, 1])
    gap = (past >= 0) & (t[:, None] - past > 8) & ~on[None]
    views = dict(
        all=now,
        history=now & gap.any(1),
        no_history=now & ~gap.any(1),
        early=now & (t < 128),
        later=now & (t >= 148),
        future=mask,
    )
    locked = read("motor_lock")
    r = {k: restore("motor_test_" + k) for k in ARMS}
    res = {}
    for name, v in r.items():
        row = {}
        ref = r[locked["sight"]]
        for k, use in views.items():
            if k == "future":
                row[k] = dict(nll=measure(e, v["nll_full"].mean(0), use, ref["nll_full"].mean(0)))
            else:
                row[k] = dict(
                    nll=measure(e, v["nll_full"][:, :, 0].mean(0), use, ref["nll_full"][:, :, 0].mean(0)),
                    accuracy=measure(
                        e,
                        (v["pred_full"][:, :, 0] == y[None, :, 0]).mean(0),
                        use,
                        (ref["pred_full"][:, :, 0] == y[None, :, 0]).mean(0),
                    ),
                )
        row["seeds"] = v["nll_full"][:, now, 0].mean(1)
        row["goal"] = (
            measure(e, (v["goal"] == restore("labels_dev")["goal"][None]).mean(0), mask)
            if ":" in name and "parallel" not in name
            else None
        )
        for arm in ["empty", "wrong", "swap", "hidden", "screen", "blank"]:
            if "p_" + arm in v:
                diff = (v["nll_" + arm] - v["nll_full"]).mean(0)
                row[arm] = dict(
                    tv=measure(e, 0.5 * abs(v["p_" + arm] - v["p_full"]).sum(-1).mean(0), now),
                    harm=measure(e, diff[:, 0], now),
                    future=measure(e, diff, mask),
                    changed=measure(e, (v["pred_" + arm][:, :, 0] != v["pred_full"][:, :, 0]).mean(0), now),
                )
        res[name] = row
        log(
            name,
            round(row["all"]["nll"]["mean"], 4),
            round(row["all"]["accuracy"]["mean"], 4),
            round(row["future"]["nll"]["mean"], 4),
            row.get("swap", {}).get("harm"),
        )
    write("imitation", dict(reference=locked["sight"], selected=locked["memory"], trials=res))


if __name__ == "__main__":
    if sys.argv[1] == "motor":
        motor()
    else:
        for tag in ("old", "5", "7"):
            choice(sys.argv[1], tag, list(read("selection_" + sys.argv[1])["cases"]))
