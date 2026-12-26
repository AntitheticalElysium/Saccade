"""Selectivity and timing of the waking contribution. One-world block/paired uncertainties."""

from paired import np, D, ci_diff, estimate, dump, bootstrap, ci
from forecast_metrics import (
    groupset,
    c,
    wake,
    parameters,
    tm,
    tired,
    woke,
    target,
    ids,
    receiver,
    signed,
    native,
    show,
)


def run():
    a = dict(np.load(D / "events.npz"))
    when = wake["prior"] - 1
    active = (when >= (wake["life0"] + 1)) & (when + 1 < wake["blockbase"]) & wake["had"]
    assert (~active | wake["available"]).all()

    late = tm >= 1265
    arms = ["remove", "before", "after", "payment", "surprise", "both"]
    times_since = tm - wake["prior"]
    cases = {
        "repeat": active & woke,
        "rep_paid_like": active & woke & (c["dhealth"] == 0),
        "nearby": active & woke & (times_since < 256),
        "far": active & woke & (times_since >= 256),
        "older_500": active & woke & (times_since >= 500),
        "before_waking": active & tired & ~woke,
        "awake": active & ~tired,
        "all_direct": active,
        "late": late & active,
        "unpaid": woke & wake["had"],
        "pretreatment": ~wake["had"],
        "initial": wake["first"],
    }
    own = a["own"]
    rates = {}
    for n, m in cases.items():
        ids0 = receiver[m]

        if not len(ids0):
            continue
        r = rates[n] = dict(
            n=int(m.sum()),
            worlds=len(np.unique(ids0)),
            base_alt_log_odds=ci_diff((own[:, :, 1] - own[:, :, 0])[m], ids0),
        )
        for mode in arms:
            other = a[mode]
            d = own - other
            rel = d[:, :, 0] - d[:, :, 1]
            hurt = d[:, :, 0]
            v = estimate([hurt[m], rel[m], abs(hurt[m])], ids0)
            r[mode] = dict(hurt=v[0], hypothetical=v[1], absolute=v[2])
        v = estimate(
            [
                (a["before"][:, :, 0] - a["remove"][:, :, 0])[m],
                (a["after"][:, :, 0] - a["remove"][:, :, 0])[m],
                (a["payment"][:, :, 0] - a["both"][:, :, 0])[m],
                (a["surprise"][:, :, 0] - a["both"][:, :, 0])[m],
            ],
            ids0,
        )
        r.update(vs_before=v[0], vs_after=v[1], incremental_surprise=v[2], incremental_payment=v[3])
        r["trace"] = {
            k: estimate([x[m] for x in a["trace"][:, :, j].transpose(2, 0, 1)], ids0)
            for j, k in enumerate(("null", "own", "previous", "after", "entropy"))
        }
        if n in ("repeat", "far", "rep_paid_like", "awake", "before_waking"):
            print(n, r["n"], r["worlds"], *(show(r[z]["hurt"]) for z in arms), flush=True)
    ties = np.load(D / "fatigue_groups.npz")["groups"]
    assert len(np.unique(ties.flatten())) == 4 * len(ties)
    assert np.all(np.isfinite(a["different"][ties.flatten()]))
    delta = a["matched"] - a["different"]
    subsets = {
        **groupset,
        "first_sleep_nonwaking": tired & ~woke & ~wake["had"],
        "awake_alive": ~tired & ~c["death"],
    }
    for k, m in enumerate(
        (wake["earlier"] == 0, (wake["earlier"] >= 1) & (wake["earlier"] < 3), wake["earlier"] >= 3)
    ):
        subsets[f"sleep_{k}"] = m & tired & ~wake["had"]
    for n in (10, 20, 30, 45, 60):
        subsets[f"first_{n}"] = tired & ~wake["had"] & (parameters["fatigue_period"][:, None] == n)
    crossover = {tag: signed(delta, "fatigue_period", m, ties) for tag, m in subsets.items()}
    y = native(2)[0][:, 0, :, 0]
    old_runs = sorted((D / "run").glob("event_*.npz"))
    cons = []
    for f in old_runs:
        j = int(f.stem.split("_")[1])
        z = np.load(f)
        cons.append([np.mean(abs((a["own"][j] - a[k][j])[:, 0] - (z["own"] - z[k])[:, 0])) for k in arms])
    diagnostics = dict(
        mean_diff_gpu=float((own[:, :, 0] - y).mean()),
        corr=float(np.corrcoef(y.ravel(), own[:, :, 0].ravel())[0, 1]),
        packed_controls=len(old_runs),
        previous_run_mean=np.mean(cons, axis=0) if cons else None,
        max_before=float(max(abs(a[k][~wake["had"]] - own[~wake["had"]]).max() for k in arms)),
    )
    print(diagnostics)
    for tag in [
        "late",
        "sleep_beginning",
        "sleep_again",
        "late_awake",
        "late_asleep",
        "first_sleep_nonwaking",
        "first_10",
        "first_30",
        "sleep_0",
        "sleep_2",
    ]:
        print(tag, crossover[tag])
    dump("event_effect", dict(units="nats", checks=diagnostics, rows=rates, fatigue=crossover))


if __name__ == "__main__":
    run()
