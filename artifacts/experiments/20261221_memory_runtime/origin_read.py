"""Likelihood of a current view at a matched well-defined time after reset."""

from assay import *
import sequence as seq


def collect():
    model = seq.Match().eval()
    model.load_state_dict(torch.load(cache / "match.pt", map_location="cpu", weights_only=True))
    actual = np.load(here / "origin_events.npz")
    a = []
    for b, (name, folder, groups) in enumerate(seq.panels[-3:]):
        est, prob = seq.test(model, folder, groups, False)["same4"]
        pred = est * (prob[:, None] >= 0.9)
        a.append(
            dict(
                w=actual[name + "_world"] + 96 * b,
                t=actual[name + "_t"],
                life=actual[name + "_life"],
                length=actual[name + "_length"],
                truth=actual[name + "_truth"],
                pred=pred,
            )
        )
    fields = {k: np.concatenate([u[k] for u in a]) for k in a[0]}
    alert = np.unique(fields["w"][np.any((fields["truth"] != 0) | (fields["pred"] != 0), axis=1)])
    others = np.random.default_rng(1715).choice(np.setdiff1d(np.arange(288), alert), 12, replace=False)
    print("worlds", len(alert), len(others))
    np.savez_compressed(cache / "pose.npz", ids=np.r_[alert, others], **fields)


def cases():
    a = dict(np.load(cache / "pose.npz"))
    return a, a.pop("ids")


@torch.no_grad()
def run():
    start()
    m = panel.getarm("joint")
    atlas, ids = cases()
    read = panel.judge.load_reader(panel.judge.READER, encode.CK, dev)
    tic = time.monotonic()
    for w in ids:
        dest = cache / f"origin_{w}.npz"
        if dest.exists():
            continue
        loc = seq.panels[-3 + w // 96][1]
        g, j = divmod(int(w % 96), 24)
        x = fixed_lane(g, j, loc)
        idx = atlas["w"] == w
        truth = atlas["truth"][idx]
        pred = atlas["pred"][idx]
        first = atlas["t"][idx]
        eligible = atlas["length"][idx] > 9
        t = first[eligible] + 8
        if not len(t):
            continue
        initial = x.z["position"].copy()
        original = x.z["anchor"].copy()
        assert np.array_equal(first, np.flatnonzero(x.z["first"])[1:])
        o = panel.history(m, [x], L=256, visual=True)
        row = dict(
            t=t,
            world=np.full(len(t), w),
            root=np.full(len(t), w // 96 * 24 + j),
            moved=np.any(truth != 0, 1)[eligible],
            adjusted=np.any(pred != 0, 1)[eligible],
            right=(truth == pred).all(1)[eligible],
        )
        for name in ["home", "private", "legacy", "oracle", "sensors"]:
            delta = truth if name == "oracle" else pred if name == "sensors" else np.zeros_like(truth)
            q = np.vstack([np.zeros((1, 2), int), delta])
            flags = (
                np.r_[True, (truth == 0).all(1)]
                if name == "legacy"
                else np.full(len(truth) + 1, name != "private")
            )
            x.z["position"] = initial + q[x.z["life"] - 1]
            x.z["anchor"] = flags[x.z["life"] - 1]
            x.ix = index(x.z)
            a = []
            for off in range(0, len(t), 8):
                query = t[off : off + 8]
                series = dict(
                    t=query,
                    cell=np.full(len(query), -1),
                    truth=np.zeros(len(query), int),
                    world=np.full(len(query), g * 24 + j),
                )
                a.append(score(m, x, o, series, read, "reference")[:, 2])
            row[name] = np.concatenate(a)
        np.savez_compressed(dest, **row)
        print(w, len(t), round(time.monotonic() - tic, 1), flush=True)
    grade()


def grade():
    a, ids = cases()
    expect = (a["length"] > 9) & np.isin(a["w"], ids)
    p = [dict(np.load(cache / f"origin_{w}.npz")) for w in ids if (expect & (a["w"] == w)).any()]
    all = {k: np.concatenate([v[k] for v in p]) for k in p[0]}
    assert expect.sum() == len(all["t"])
    names = ["home", "private", "legacy", "oracle", "sensors"]
    info = {}
    for k, mask in [
        ("moved", all["moved"]),
        ("corrected", all["moved"] & all["right"]),
        ("false", ~all["moved"] & all["adjusted"]),
        ("all_fixed", ~all["moved"]),
    ]:
        group = all["root"][mask]
        _, mapping = np.unique(group, return_inverse=True)
        total = len(np.unique(group))
        w = units(total)
        den = np.bincount(mapping)
        base = np.bincount(mapping, weights=all["home"][mask])
        info[k] = dict(n=int(mask.sum()), roots=total, arms={})
        for name in names:
            c = np.bincount(mapping, weights=all[name][mask])
            info[k]["arms"][name] = dict(
                mse=c.sum() / den.sum(),
                delta=c.sum() / base.sum() - 1,
                ci=np.percentile((w @ c) / (w @ base) - 1, [2.5, 97.5]).tolist(),
            )
        print(k, info[k]["n"], total, [round(x["mse"], 5) for x in info[k]["arms"].values()])
    save("origin_read", info)
    np.savez_compressed(here / "origin_read.npz", **all)


if __name__ == "__main__":
    if "collect" in sys.argv:
        collect()
    elif "grade" in sys.argv:
        grade()
    else:
        run()
