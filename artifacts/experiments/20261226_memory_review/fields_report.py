"""Direct field use. Keep native scope and pair correspondence. Formatting and comparisons only."""

from paired import D, R, G, load, estimate, np, dump
from forecast_metrics import native, groupset, receiver


def main():
    item = native(2, blank=True)
    if not item:
        return
    z = load("craftax", 2, "blank")
    x, names, idx = item
    assert x.shape[:2] == (72, 7)
    assert len(np.unique(idx)) == 72
    a = x[:, :, :, 0]
    f = native(2)[0][idx, 0, :, 0]
    check = abs(f - a[:, 0])
    print("control", names, check.mean(), check.max())
    out = dict(own_max=check.max(), own_mae=check.mean(), names=names)
    h = np.asarray(z["held"])
    fields = z["fields"].tolist()
    count = (h.shape[-1] - 4) // 2
    assert count == 2 * len(fields)
    summary = []
    for j, row in enumerate(h.mean(0)):
        q = row[:count]
        weight = row[count : count * 2]
        info = dict(
            answer=row[-4], geometric_age=np.exp(row[-3]), sharpness=np.exp(row[-2]), recency=np.exp(row[-1])
        )
        for l, n in enumerate(fields):
            sl = slice(2 * l, 2 * l + 2)
            info[n] = dict(share=weight[sl].sum(), occupied=(q[sl] * weight[sl]).sum())
        summary.append(info)
    out["heads"] = summary
    for task in (0, 1):
        z = x[:, :, :, task]
        losses = z[:, 0, None] - z
        scores = {n: losses[:, j] for j, n in enumerate(names[1:], 1)}
        scores.update(
            forecast_loss=-z[:, 0],
            surprise_beyond_payment=losses[:, 3] - losses[:, 1],
            payment_beyond_surprise=losses[:, 3] - losses[:, 2],
            combined_less_sum=losses[:, 3] - losses[:, 1] - losses[:, 2],
        )
        r = out["reward" if task == 0 else "conditional_end"] = {}
        for key, on in groupset.items():
            mask = on[idx]
            ids = receiver[idx][mask]
            r[key] = dict(
                n=int(mask.sum()),
                maps=len(np.unique(ids)),
                **dict(zip(scores, estimate([u[mask] for u in scores.values()], ids))),
            )
            if task == 0 and key in ("all", "late", "late_awake", "late_asleep", "sleep_once", "woken_unpaid"):
                print(
                    key,
                    r[key]["n"],
                    *[n + ":" + str(np.round(np.array(r[key][n]) * 1000, 3).tolist()) for n in names[1:6]],
                )
    dump("field_use", out)


if __name__ == "__main__":
    main()
