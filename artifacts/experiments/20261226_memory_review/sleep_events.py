"""Audit the post-hoc sleep finding at 2765f879 using the simulator achievement bit and the exact read clock."""

from paired import np, D, load, dump, estimate
from design import SOURCE, meta


def collect():
    info = dict(np.load(D / "craftax_metadata.npz"))
    rows = []
    for g in range(89, 95):
        with np.load(SOURCE / f"batch-{g:06d}.npz") as z:
            ach = z["s_ach"][:, 15]
            nap = z["s_sleep"]
            T = z["ep_T"]
            w = z["ep_world"]
            body = z["s_body"]
            offsets = np.r_[0, (T + 1).cumsum()]
            for j in range(24):
                i = (g - 89) * 24 + j
                ix = np.flatnonzero(w == 2136 + i)
                s = slice(offsets[ix[0]], offsets[ix[-1] + 1])
                paid, asleep, en = ach[s], nap[s], body[s, 3]
                t = info["clock"][i]
                b = (t // 64) * 64
                y = info["reward"][i]
                first = paid[t + 1] & ~paid[t]
                payment = (y > 0.5) & asleep[t]
                woke = asleep[t] & ~asleep[t + 1]
                got = np.zeros(len(paid), int)
                got[t + 1] = first
                tk = np.arange(len(paid))
                peak = np.where(got > 0, tk, -1)
                previous = np.maximum.accumulate(peak)
                show = previous[t]
                in_life = (show >= (t - info["step"][i])) & (show <= b)
                before = previous[b]
                origin = t - info["step"][i]
                earlier = got.cumsum()[origin]
                total = got.cumsum()[t]
                assert np.array_equal(first, info["new_ach"][i].astype(bool) & asleep[t])
                assert np.array_equal(asleep[t], info["sleep"][i])
                assert np.all(paid[t] == (show >= origin))
                rows.append(
                    dict(
                        first=first,
                        paid_proxy=payment,
                        had=paid[t],
                        woke=woke,
                        prior=show,
                        available=in_life,
                        prior_at_read=before,
                        old_reward=total - earlier,
                        earlier=earlier,
                        energy=en[t],
                        de=en[t + 1] - en[t],
                        blockbase=b,
                        life0=origin,
                    )
                )
    d = {k: np.stack([q[k] for q in rows]) for k in rows[0]}
    with open(D / "waking.npz", "wb") as f:
        np.savez_compressed(f, **d)
    return d


def donor_labels(d, c):
    # The first row of a block has just settled the previous entry. The forecast of outcome t uses the query at t-1.
    ext = {}
    paid = d["paid_proxy"]
    for orig in [True, False]:
        out = []
        for i in range(len(paid)):
            j = (i + 72) % 144
            t = c["clock"][j]
            y = paid[j] if orig else d["first"][j]
            flag = np.zeros(t[-1] + 2, bool)
            cum = np.zeros(t[-1] + 2, int)
            flag[t + 1] = y
            cum[:] = flag.cumsum()
            start = np.repeat(t[c["step"][j] == 0], np.bincount(c["life"][j]) + 1)
            seen = cum - flag if orig else cum
            y = seen > cum[start]
            ix = ((c["clock"][i] + int(orig)) // 64) * 64
            out.append(y[ix.clip(0, len(y) - 1)])
        ext["published" if orig else "exact"] = np.stack(out)
    return ext


def check(stage):
    a = load("craftax", stage, "rewards")
    if a is None:
        return
    r = a["rows"].astype(float).reshape(144, 2520, -1)
    r=r[np.argsort(r[:,0,0])]
    assert (r[:,:,0]==np.arange(144)[:,None]).all()
    c = dict(np.load(D / "craftax_metadata.npz"))
    d = dict(np.load(D / "waking.npz"))
    np.testing.assert_array_equal(c["clock"] + 1, r[:, :, 1])
    np.testing.assert_allclose(c["reward"], r[:, :, 2])
    ids = r[:, :, 0].astype(int)
    l = r[:, :, 1] >= 1265
    output = {}
    base = d["first"]
    prior = d["had"]
    nap = c["sleep"]
    woke = d["woke"]
    diff = r[:, :, 4] - r[:, :, 6]
    empty = r[:, :, 4] - r[:, :, 8]
    rates = meta()["fatigue_period"][:, None]
    donor = donor_labels(d, c)
    rec = dict(
        all=l,
        sleep=l & nap,
        awake=l & ~nap,
        firstsleep=nap & ~prior,
        repeatsleep=nap & prior,
        first=base,
        repeat=woke & prior,
        benefit_before=l & nap & ~woke,
        benefit_first=l & base,
        benefit_after=l & woke & prior,
        neither=nap & prior & ~d["available"],
        possible=nap & d["available"],
        repeat_available=woke & d["available"],
        no_credit_event=nap & ~woke,
        unpaid_wake=woke & prior,
        first_after=base & (d["earlier"] > 0),
        paid_while_sleeping=d["paid_proxy"],
    )
    for key, v in donor.items():
        pay = base if key == "exact" else d["paid_proxy"]
        rec[key + "_cost_paid"] = pay & v
        rec[key + "_cost_fresh"] = pay & ~v
    for rate in np.unique(rates):
        for j, m in enumerate((d["earlier"] == 0, (d["earlier"] > 0) & (d["earlier"] < 3), d["earlier"] >= 3)):
            rec[f"sleep_{int(rate)}_prior{j}"] = nap & ~prior & (rates == rate) & m
    for k, m in rec.items():
        if not m.any():
            continue
        x = estimate([diff[m], empty[m], -r[:, :, 4][m]], ids[m] % 72)
        output[k] = dict(
            n=int(m.sum()),
            worlds=len(np.unique(ids[m])),
            other=x[0],
            empty=x[1],
            loss=x[2],
            late_total=float(diff[m & l].sum() / l.sum()),
        )
        if (
            k
            in (
                "all",
                "awake",
                "sleep",
                "first",
                "repeat",
                "possible",
                "repeat_available",
                "neither",
                "benefit_before",
                "benefit_first",
                "benefit_after",
            )
            or "cost" in k
        ):
            print(
                k,
                int(m.sum()),
                np.round(x[0], 5),
                np.round(x[1], 5),
                "contribution",
                round(output[k]["late_total"] * 1000, 5),
            )
    dump(f"native_sleep_{stage}", output)


if __name__ == "__main__":
    q = collect()
    print("event counts", [(k, int(v.sum())) for k, v in q.items() if v.dtype == bool])
    for k in (1, 2):
        check(k)
