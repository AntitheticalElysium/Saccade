"""Check independent reductions and save compact per-episode receipts alongside the results."""

from .base import C, OUT, HERE, parts, np, write
import hashlib
import json


def check(k):
    return json.loads((HERE / (k + ".json")).read_text())


def verify():
    game = parts("game")
    n = len(game["action"])
    assert n == 192
    arrays = {}
    compact = {}

    def add(name, **fields):
        for k, v in fields.items():
            arrays[name + "_" + k] = v

    original = np.load(C.OLD / "stochastic.npz")
    for a, b in [("move", "step"), ("dead", "end"), ("reward", "reward")]:
        np.testing.assert_array_equal(game[a][:, 0], original[b])
    assert np.all(game["action"][:, 0, 0] != game["action"][:, 1, 0])
    np.testing.assert_array_equal(game["action"][:, 0, 1:], game["action"][:, 1, 1:])

    def total(r, d):
        alive = np.ones(r.shape[:-1], bool)
        val = np.zeros_like(alive, float)
        for t in range(15):
            val += alive * r[..., t] * 0.997**t
            alive &= ~d[..., t]
        return val

    target = total(game["reward"][:, :, 1:], game["dead"][:, :, 1:]).mean(2)
    add(
        "truth",
        plans=game["action"],
        values=target,
        original=total(game["reward"][:, 0, 0], game["dead"][:, 0, 0]),
    )
    for arm, out, count in [("branch", "plans", 24), ("multi", "multi_plans", 12), ("older", "older", 12)]:
        r = parts(arm, count)
        np.testing.assert_array_equal(r["act"], game["action"])
        np.testing.assert_array_equal(r["mean"][:, :, :, 0, 0], r["mean"][:, :, :, 1, 0])
        np.testing.assert_array_equal(r["step"][:, :, :, 0, 0], r["step"][:, :, :, 1, 0])
        values = total(r["mean"], r["death"])
        mu = values.mean(1)
        ties = mu[:, 0] == mu[:, 1]
        select = mu[:, 1] > mu[:, 0]
        best = target.max(1)
        regret = best[:, None] - np.where(
            ties, target.mean(1)[:, None], np.where(select, target[:, 1, None], target[:, 0, None])
        )
        numbers = check(out)
        saved = numbers["15"]["store_regret"] if arm == "older" else numbers["0.997_15"]["ensemble_regret"]
        np.testing.assert_allclose(regret.mean(0), [saved["mean"], saved["reference"]], rtol=1e-6, atol=1e-7)
        add(
            arm,
            ep=r["ep"],
            regret=regret,
            values=values,
            mean=r["mean"].astype("f"),
            death=r["death"],
            rew=r["rew"].astype("f"),
        )
        compact[arm] = regret.mean(0)
        del r
    for k in ["factual", "distant", "cross", "failed", "sweep_summary", "components", "multi_components"]:
        add(k, **np.load(OUT / (k + ".npz")))
    # Check the alignment and interventions from independent raw tables.
    for name, file in [("cross", "crossover"), ("failed", "negative")]:
        m = np.load(OUT / (name + ".npz"))
        assert not set(m["query"][:, 0]) & set(arrays["multi_ep"])
        assert (m["query"][:, 3:] - m["query"][:, 1:3] - 1 >= 96).all()
        x = m["pred"][:, :, :, 0].astype(float)
        for label, j in [("outcome", 1), ("command", 3)]:
            correct = (x[:, 0, j] + x[:, 1, j + 1]) / 2.0
            other = (x[:, 1, j] + x[:, 0, j + 1]) / 2.0
            ref = check(file)["bonus_" + label]
            assert len(x) == ref["paired"]["episodes"]
            np.testing.assert_allclose(
                [correct.mean(), other.mean(), (correct - other).mean()],
                [ref["paired"][key] for key in ("mean", "reference", "difference")],
            )
            assert (correct > other).sum() == ref["sign_wins"]
    for name in ("pilot", "slow"):
        records = parts(name)
        for key in (
            "ep",
            "end",
            "reward",
            "death",
            "published_cont",
            "published_visual",
            "uniform_visual",
            "uniform_cont",
        ):
            np.testing.assert_array_equal(records[key], np.load(C.OUT / "grade.npz")[key])
        for head in (
            ["slow"]
            if name == "slow"
            else ["fixed", "new", "rescale", "scale", "published", "candidate", "uniform"]
        ):
            for key in ("reward", "cont", "visual"):
                add("dev", **{head + "_" + key: records[head + "_" + key].mean(1)})
    add("dev", episode=records["ep"], reward=records["reward"], death=records["death"])
    ordered = check("monitor_candidate")
    log = json.loads((C.W / "predictive_gaze.jsonl").read_text().splitlines()[-1])
    for key in ordered:
        if key in log["readings"]:
            assert ordered[key] == log["readings"][key], (key, ordered[key], log["readings"][key])
    for q in HERE.glob("monitor_*.json"):
        row = check(q.stem)
        assert row["passed"] == all(
            v["lower"] >= (-0.0002 if k == "visual" else -0.01005)
            for k, v in row.items()
            if k in ["visual", "reward", "changed_reward", "continued", "termination"]
        )
        monitor = dict(np.load(OUT / (q.stem + ".npz")))
        alive = ~monitor["end"]
        episodes = monitor["episode"]
        assert len(episodes) == 4320
        for k, mask, key in [
            ("visual", ~monitor["ending"], "visual"),
            ("termination", ~alive, "cl"),
            ("changed_reward", alive & (monitor["rw"] != 0), "lp"),
            ("continued", alive, "cl"),
            ("reward", alive & (monitor["rw"] == 0), "lp"),
        ]:
            e = episodes if mask.ndim == 1 else np.broadcast_to(episodes[:, None], mask.shape)
            assert int(mask.sum()) == row[k]["events"]
            sum_ = np.bincount(e[mask], weights=monitor[key][mask], minlength=397)
            count = np.bincount(e[mask], minlength=397)
            np.testing.assert_allclose(sum_.sum() / count.sum(), row[k]["mean"], atol=2e-6)
            add(q.stem, **{k + "_sum": sum_, k + "_count": count})
    data = np.load(OUT / "matched.npz")
    one = np.load(OUT / "one.npz")
    for i, k in enumerate(C.G.KINDS, 1):
        old = one["old"] == i
        xy = C.Q.OFF[old.argmax(1)] - one["delta"]
        seen = (
            (old.sum(1) == 1)
            & ((data["old"] == i).sum(1) == 1)
            & ((data["old"] == i) & old).any(1)
            & (np.abs(xy) <= [2, 3]).all(1)
        )
        close = np.abs(xy[:, None] - C.Q.OFF).sum(-1) <= 1
        flags = [((x == i) & close).any(1)[seen] for x in (one["pred"], data["true"])]
        estimates = check("matched")[k]["seen"]["near"]
        assert estimates["n"] == seen.sum()
        np.testing.assert_allclose([x.mean() for x in flags], [estimates["mean"], estimates["reference"]])
        add("track_" + k, ep=one["ep"][seen], time=one["t"][seen], generated=flags[0], recorded=flags[1])
    sites = np.load(C.OUT / "sites.npz")["table"]
    selected = np.concatenate([parts("labels%d_" % k, 40)["ix"] for k in range(7, 11)])
    assert len(set(selected)) == 2560
    assert not set(sites[:608, 1]) & set(sites[selected, 1])
    add("training", ix=selected)
    np.savez_compressed(HERE / "paired.npz", **arrays)
    hashes = {}
    for path in [
        C.W / "ckpt_06.pt",
        C.W / "ckpt_10.pt",
        C.W / "s1/results.samples.npz",
        C.OLD / "stochastic.npz",
        HERE / "paired.npz",
    ]:
        with path.open("rb") as f:
            hashes[str(path.relative_to(C.T.ROOT))] = hashlib.file_digest(f, "sha256").hexdigest()
    write(
        "verified",
        dict(
            regrets=compact,
            inputs=hashes,
            unchanged_sites=608,
            additional_sites=len(selected),
            fields=len(arrays),
        ),
    )
    print("Paired core measurements reproduced", compact)


if __name__ == "__main__":
    verify()
