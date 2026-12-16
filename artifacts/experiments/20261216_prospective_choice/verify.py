"""Independent case accounting. Does not re-evaluate neural weights. See REPRODUCE.md."""

from .lab import W, ST, PAST, WD, EF, HERE, read, write, data, S, np
from .engine import load
from .panels import episodes
import hashlib
import sys


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def same(x, y):
    np.testing.assert_allclose(x, y, atol=1.0e-6, rtol=1.0e-6)


def export(key, d):
    p = HERE / (key + ".npz")
    np.savez_compressed(p, **d)
    with np.load(p) as z:
        for k, v in d.items():
            np.testing.assert_array_equal(z[k], v)
    return dict(fields=len(d), bytes=p.stat().st_size, sha256=sha(p))


def start():
    hdr = {k: data(k + "_panel") for k in ("train", "valid", "dev")}
    splits = {k: np.unique(z["rows"][:, 0]) for k, z in hdr.items()}
    assert not set(splits["train"]) & set(splits["valid"])
    train = episodes(False)
    dev = episodes(True)
    assert not set((u.shard, u.slot) for u in train) & set((v.shard, v.slot) for v in dev)
    a = data("dev_scores")
    ep, t, p = a["rows"].T
    sel = p == 0
    ids = np.unique(ep)
    assert len(ids) == 1009 and sel.sum() == 3027
    assert (np.bincount(ep[sel]) == 3).all()
    g = load("dev")
    assert g["reward"].shape == (6029, 8, 16, 5)
    q = np.arange(len(t))
    f = (~g["dead"]).cumprod(-1)
    survive = np.concatenate([np.ones_like(f[..., :1]), f[..., :-1]], -1)
    returns = (g["reward"] * survive * 0.997 ** np.arange(5)).sum(-1).mean(2)
    same(a["total"], returns)
    writeup = read(HERE / "decisions.json")
    for k in ("ordinary", "enriched", "clear"):
        keep = sel if k == "ordinary" else ~sel
        for tag, u in writeup[k]["arms"].items():
            val = a[tag]
            if k == "clear":
                val = np.where(a["clear"][None], val, -np.inf)
            if tag != "uniform":
                j = val.argmax(-1)
                same(returns[q, j][:, keep].mean(1), u["total"])
    left = a["address"].argmax(-1)
    right = a["visible"].argmax(-1)
    diff = (returns[q, left] - returns[q, right]).mean(0)
    pooled = diff[sel].reshape(len(ids), 3).mean(1)
    check = writeup["ordinary"]["contrast"]["address_visible"]["total"]
    same(pooled.mean(), check["difference"])
    # Independent resampling implementation and random stream. The denominator is constant on this panel.
    rng = np.random.default_rng(16122026)
    intervals = np.quantile(
        np.concatenate([pooled[rng.integers(len(ids), size=(500, len(ids)))].mean(1) for _ in range(20)]),
        [0.025, 0.975],
    )
    assert np.max(np.abs(intervals - check["ci95"])) < 0.001
    z = data("reprojected")
    for a1 in ["store", "sight"]:
        rec = read(HERE / "reprojected.json")["ordinary"]["sight"]["total"]
        same(returns[q, z[a1].argmax(2)][:, sel].mean(), rec["mean" if a1 == "store" else "reference"])
    for m in ("valid", "dev"):
        g0 = data(m + "_panel")
        times = g0["rows"]
        assert ((times[:, 1] <= 255) & (times[:, 1] >= 16)).all()
        assert len(np.unique(times[:, :2], axis=0)) == len(times)
        assert np.all(g0["eligible"][times[:, 2] == 1])
    v = data("passive_dev")
    for a1 in ("true", "visible"):
        rec = read(HERE / "passive_dev.json")["ordinary"]["true"]["total"]
        # Unavailable sites deliberately receive identical default predictions. Reconstruct ties independently.
        best = v[a1] == v[a1].max(-1, keepdims=True)
        payoff = (returns * best).sum(-1) / best.sum(-1)
        same(payoff[:, sel].mean(), rec["mean" if a1 == "true" else "reference"])
    ex = read(HERE / "example.json")
    i = ex["index"]
    assert (left[:, i] == ex["address"]).all() and (right[:, i] == ex["visible"]).all()
    assert ex["exchange"]["choices"] == [ex["visible"]] * 3
    assert np.all(g["reward"][i, ex["address"], :, -1] == 1) and np.all(g["reward"][i, ex["visible"]] == 0)
    report = dict(
        counts={k: len(v["rows"]) for k, v in hdr.items()},
        dev_tapes=int(np.prod(g["reward"].shape[:-1])),
        extra_ci=intervals,
    )
    arrays = {
        k: z
        for k, z in a.items()
        if k
        in (
            "rows",
            "total",
            "CTRL",
            "clear",
            "eligible",
            "ages",
            "final",
            "moves",
            "negative",
            "death",
            "visible",
            "current",
            "address",
            "query",
        )
    }
    for k, vv in {
        **a,
        **{"map_" + k: h for k, h in z.items()},
        **{"watch_" + k: h for k, h in v.items()},
        **{"remove_" + k: h for k, h in data("intervened").items()},
        **{"combo_" + k: h for k, h in data("secondary").items()},
    }.items():
        if vv.ndim == 3 and vv.shape[-1] == 8:
            if k in a:
                np.testing.assert_allclose(vv, a[k])
            arrays["choice_" + k] = vv.argmax(2).astype("b")
            top = vv == vv.max(2, keepdims=True)
            if (top.sum(2) > 1).any():
                arrays["ties_" + k] = np.packbits(top, axis=-1)[:, :, 0]
    arrays.update(tape_reward=g["reward"].astype("f"), tape_dead=g["dead"], tape_advance=g["steps"].any(-1))
    return arrays, report


def finish(a, r):
    for key in ("play", "replay"):
        z = data(key)
        assert len(set(z["ep"])) == 192
        v = read(HERE / (key + ".json"))
        for method, m in v.items():
            dead = z[method + "_death"]
            live = np.concatenate((np.ones_like(dead[:, :1]), (~dead).cumprod(1)[:, :-1]), 1)
            raw = (z[method + "_reward"] * live * 0.997 ** np.arange(25)).sum(1)
            same(raw.mean(), m["total"]["mean"])
            np.testing.assert_array_equal(
                a["CTRL"][z[method + "_plans"]].reshape(192, 25), z[method + "_action"]
            )
        a.update({key + "_" + k: item for k, item in z.items()})
    for key, count in (("early", 928), ("night", 640)):
        z = data(key)
        assert len(z["ep"]) == count and len(np.unique(z["ep"])) == count
        scores = read(HERE / (key + ".json"))
        for arm, control in [("address", "visible"), ("store", "sight")]:

            def paired(tag):
                action = z[tag + "_action"]
                bundle = action.reshape(count, 5, 5)
                assert (bundle[:, :, None] == a["CTRL"][None, None]).all(-1).any(-1).all()
                dead = z[tag + "_dead"]
                rwd = z[tag + "_reward"]
                alive = np.concatenate([np.ones_like(dead[:, :1]), (~dead).cumprod(1)[:, :-1]], 1)
                return (rwd * alive * 0.997 ** np.arange(25)).sum(1), dead.any(1).astype(float)

            for m, one, two in zip(["total", "death"], paired(arm), paired(control)):
                same((one - two).mean(), scores[arm + "_vs_" + control][m]["difference"])
        a.update({key + "_" + k: item for k, item in z.items()})
    r["paired"] = export("paired", a)
    diag = {}
    for key in (
        "detection",
        "center_excluded",
        "captures",
        "s1_outcomes",
        "stale",
        "gpu_cross",
        "gpu_failed",
        "expected",
    ):
        raw = data(key)
        diag.update({key + "_" + k: v for k, v in raw.items()})
    g = data("gpu_cross")
    np.testing.assert_array_equal(g["query"], np.load(ST / "cross.npz")["query"])
    z = g["pred"]
    for j, n in enumerate(["nearest", "before", "after", "placed"]):
        mask = g["control"][:, :, j] >= 0
        check = read(HERE / "reward.json")["cross"][n]["command"]
        same(
            (z[:, [0, 1], [3, 4], 0] - z[:, [0, 1], [5 + j * 2, 6 + j * 2], 0])[mask].mean(),
            check["difference"],
        )
    assert read(HERE / "detection.json")["parity"] == 0
    eye = data("eye_rows")
    meta = read(HERE / "eye_results.json")
    assert meta["first_six_max"] < 1.0e-6
    for group in ("episode", "ending"):
        diag[group] = eye[group]
    for j, k in enumerate(["original", "served", "slow", "refresh"]):
        v = eye[str(j) + "visual"]
        same(v[~eye["ending"]].mean(), meta["all"]["stats"][k + "_uniform"]["visual"]["mean"])
        diag[k + "_visual"] = v
        for cohort, mask, stat in [
            ("reward", ~eye["end"] & (eye["reward"] == 0), "lp"),
            ("changed_reward", ~eye["end"] & (eye["reward"] != 0), "lp"),
            ("continued", ~eye["end"], "cl"),
            ("termination", eye["end"], "cl"),
        ]:
            diag[cohort + "_n"] = mask.sum(2).astype("i")
            diag[k + "_" + cohort] = (eye[str(j) + stat] * mask).sum(2, dtype=float)
            same(
                diag[k + "_" + cohort].sum() / mask.sum(),
                meta["all"]["stats"][k + "_uniform"][cohort]["mean"],
            )
    ez = data("expected")
    mask = ez["same"]
    np.testing.assert_array_equal(ez["scores"][mask, :2], ez["scores"][mask, 2:])
    assert int(mask.sum()) == 571
    for j, metric in enumerate(("negative_reward", "death")):
        for k, name in enumerate(("eye", "uniform", "uniform_last", "eye_last")):
            same(ez["scores"][:, k, j].mean(), read(HERE / "expected.json")[metric]["all"][name]["mean"])
    r["equal_last"] = int(mask.sum())
    r["night_rgb"] = [
        dict(
            group=p.stem,
            differences=len(np.load(p)["where"]),
            max=int(np.load(p)["max_error"]),
            fields=int(np.load(p)["fields"]),
        )
        for p in sorted((HERE / "run").glob("night_pixels_*.npz"))
    ]
    r["diagnostics"] = export("diagnostic_rows", diag)
    files = [
        W / "ckpt_10.pt",
        W / "ckpt_07.pt",
        W / "ckpt_06.pt",
        W / "s1/results.samples.npz",
        W / "s1/results.reader.pt",
        S.LABELS / "s0_dev_labels.npz",
        S.LABELS / "s0_train_labels.npz",
        WD / "creatures_gpu.json",
        WD / "belief_gpu.json",
        EF / "evaluate.json",
        PAST / "effect16201.pt",
        ST / "cross.npz",
    ]
    r["sha256"] = {str(p.relative_to(HERE.parents[2])): sha(p) for p in files}
    write("verified", r)
    print(r)


if __name__ == "__main__":
    a, r = start()
    if "--quick" in sys.argv:
        print(r)
    else:
        finish(a, r)
