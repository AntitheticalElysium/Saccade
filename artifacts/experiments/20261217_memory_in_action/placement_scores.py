"""On identical starts, check what the archive contains and what the world actually produces."""

from .core import torch, np, restore, save, write, cat, RUN, log, measure, OLD
from .freshness import fit, get


def main():
    heads = []
    for s in [19061, 19062]:
        head = fit("store", s, True)
        heads.append(head)
        p = head(get("dev", "store")[0]).softmax(-1)
        torch.testing.assert_close(
            p, torch.tensor(restore("probe_store")["pred"][s - 19061]), atol=1e-5, rtol=1e-5
        )
    q = restore("reroute")
    e, t, new, idx = q["rows"].T
    actual = q["y"]
    shots = cat([dict(np.load(p)) for p in sorted(RUN.glob("stale_????.npz"))])
    order = shots["idx"].argsort()
    np.testing.assert_array_equal(shots["idx"][order], np.arange(len(e)))
    rows = {k: v[order] for k, v in shots.items()}
    c = restore("camera")
    edit = np.zeros_like(q["clear"])
    edit[:, c["cells"]] = rows["edit"]
    preds = {}
    probe = {}
    records = {}
    for arm in ("native", "latest", "first", "snapshot", "empty"):
        v = rows[arm + "_draw"]
        preds[arm] = (v == actual[:, None]).mean(1)
        states = torch.tensor(rows[arm + "_store"]).float()
        pred = np.stack([h(states).argmax(-1).numpy() for h in heads], 1)
        records[arm + "_probe"] = pred
        probe[arm] = (pred == actual[:, None]).mean(1)
    summary = {}
    discovery = np.load(OLD.OUT / "stale.npz")["x"].astype(int)
    bins = np.zeros_like(edit)
    for a in discovery:
        i = np.where((e == a[0]) & (t == a[1]))[0]
        assert len(i) == 1
        bins[i, a[2]] = a[6] * 2 < a[5]
        assert actual[i, a[2]] == a[4] and q["changed"][i, a[2]]
    for key, m in [
        ("original", q["changed"] & ~new[:, None].astype(bool)),
        ("new", q["changed"] & new[:, None].astype(bool)),
        ("all", q["changed"]),
        ("few", q["changed"] & bins),
        ("affected", q["changed"] & edit),
        ("stable", q["stable"]),
        ("unseen", q["unseen"]),
        ("recent", q["recent"]),
        ("clear", q["clear"]),
    ]:
        r = dict(coverage=measure(e, edit, m))
        for name in preds:
            r[name] = dict(
                visible=measure(e, preds[name], m, preds["native"]),
                decodable=measure(e, probe[name], m, probe["native"]),
                sensitivity=measure(e, preds[name], m, probe[name]),
                draws=preds[name][m].mean() if m.any() else None,
            )
        r["last_write_advantage"] = measure(e, preds["snapshot"], m, preds["latest"])
        summary[key] = r
        log(
            key,
            r["coverage"],
            [(k, round(r[k]["visible"]["mean"], 3), round(r[k]["decodable"]["mean"], 3)) for k in preds]
            if m.any()
            else None,
        )
    save("drawing", **q, **records, **{k: v for k, v in rows.items() if k.endswith("_draw")}, eligible=edit)
    write("placement", summary)


if __name__ == "__main__":
    main()
