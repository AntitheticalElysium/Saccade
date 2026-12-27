"""Independent arithmetic from saved frames, probabilities, games and clock records."""

from pathlib import Path
import numpy as np
import json

H = Path(__file__).resolve().parent
S = H.parent
AP = S / "20261227_ap1_shared"
AW = S / "20261227_aw1_refinement"
E = S / "20261226_query_speed"
A = H.parents[1]


def read(f):
    return json.loads(f.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def training():
    run = A / "saccade_ap1_shared_craftax/p1_world1"
    assert (run / "latest.pt").samefile(run / "ckpt_10.pt")
    seen = [q for q in lines(run / "log.jsonl") if "monitor" in q]
    prior = [q for q in lines(A / "saccade_ap15/p1_world1/log.jsonl") if "monitor" in q]
    assert len(seen) == len(prior) == 10
    views = lines(run / "predictive_gaze.jsonl")
    actual = [q for q in views if "chunk_frames" in q]
    version = [q["served_version"] for q in views if "release_frames" in q]
    assert len(actual) == 15625 and len(version) == 10
    total = sum(q["chunk_frames"] for q in actual)
    share = sum(q["chunk_frames"] * q["learned_fraction"] for q in actual) / total
    assert total == 25600000 and abs(share - 0.4) < 1e-6
    cost = {}
    for k, name in [("craftax", "learning_craftax_price"), ("maze", "scout_maze_price")]:
        d = read(E / (name + ".json"))
        clocks = [a["ms"] for a in d["runs"]]
        cost[k] = dict(n=d["n"], ms=clocks, change=(clocks[-1] / clocks[0] - 1))
    return dict(
        eye=version,
        share=share,
        frames=total,
        pricing=cost,
        clock=read(AP / "wall.json")["wall"],
        g1=[prior[-1]["monitor"]["g1"], seen[-1]["monitor"]["g1"]],
    )


def forecast():
    with np.load(S / "20261226_memory_review/craftax_metadata.npz") as d:
        masks = {"late": d["clock"].astype(int) + 1 >= 1265}
        masks["late_awake"] = masks["late"] & ~d["sleep"]
    ref = read(AP / "outcomes_10_old_10.json")
    verified = {}
    for version in ("new", "old"):
        v = np.zeros((144, 4, 2520, 2))
        for a in range(72):
            with np.load(AP / f"run/forecast_{version}_10/{a:02d}.npz") as x:
                assert list(x["ids"]) == [a, a + 72]
                v[x["ids"]] = x["score"]
        for key, m in masks.items():
            error = -v.transpose(0, 2, 1, 3)[m].mean(0)
            base, wrong, empty, life = error
            name = version + "_" + key
            verified[name] = dict(
                n=m.sum(), loss=base, foreign=wrong - base, empty=empty - base, current_life=life - base
            )
            for j, metric in enumerate(("reward", "continuation")):
                summary = ref[metric][key]
                assert abs(base[j] - summary["nll" if version == "new" else "reference_nll"][0]) < 1.0e-8
                assert (
                    abs(
                        wrong[j]
                        - base[j]
                        - summary["foreign_cost" if version == "new" else "baseline_foreign_cost"][0]
                    )
                    < 1.0e-8
                )
        with np.load(AP / f"run/whole_{version}_10.npz") as d:
            cells = d["rows"]
            test = np.isin(cells[:, 2], [1, 2, 3])
            verified[version + "_returns"] = dict(
                n=test.sum(), own=cells[test, 3].astype(float).mean(), off=cells[test, 4].astype(float).mean()
            )
    return verified


def actuate():
    root = AW / "run" / "main4"
    w = read(AW / "main4_verified.json")
    log = lines(root / "log.jsonl")
    assert len(log) == 1250 and sum(r["n"] for r in log) == 423663 and log[-1]["labels"] == 423663
    who = set()
    decisions = []
    for j in range(144):
        a = np.load(root / f"panel_144_8/{j:03d}.npz")
        who.add(str(a["parent"]))
        logits = a["agent"][a["keep"], :, 0].astype(float)
        target = a["action"][a["keep"]]
        raw = (
            np.logaddexp.reduce(logits, axis=-1)
            - np.take_along_axis(logits, target[:, None, None], axis=2)[..., 0]
        )
        decisions.append(np.stack([raw, logits.argmax(-1) == target[:, None]], axis=-1))
        names = a["arms"].tolist()
        a.close()
    choices = np.concatenate(decisions)
    assert len(choices) == 47112
    dec = dict(zip(names, choices.mean(0)))
    for arm, q in dec.items():
        ref = read(AW / "main4_144_8_decisions.json")["groups"]["all"]["agents"][arm]
        np.testing.assert_allclose(q, [ref["nll"][0], ref["accuracy"][0]], atol=1.0e-9)
    paths = sorted((root / "classic_16").glob("*.npz"))
    assert len(paths) == 16 * 9
    games = {}
    num = den = 0
    for fn in paths:
        with np.load(fn) as q:
            who.add(str(q["parent"]))
            valid = np.c_[np.ones(16, bool), ~q["done"][:, :-1]].cumprod(axis=1).astype(bool)
            np.testing.assert_array_equal(q["valid"], valid)
            name = fn.stem.rsplit("_", 1)[0]
            games.setdefault(name, []).extend((q["reward"] * valid).sum(1, dtype=float))
            if "different" in q:
                num += q["different"].sum()
                den += q["both"].sum()
    assert who == {w["model"]} and {len(v) for v in games.values()} == {256}
    return dict(
        actors=dec,
        weights=who.pop(),
        valid=423663,
        held_out=len(choices),
        starts=256,
        episodes=len(paths) * 16,
        return_mean={k: float(np.mean(v)) for k, v in games.items()},
        exchange_count=[num, den],
    )


def clocks():
    cost = read(H / "card.json")
    one = read(H / "cost_start.json")["median"]
    mid = read(H / "cost_middle.json")["median"]
    low = read(H / "cost_long_uniform.json")["median"]
    high = cost["price_64"]["seconds"]
    long = cost["price_256"]["seconds"]
    prior = [
        r["eye_release_seconds"]
        for r in lines(A / "saccade_ap1_maze/p1_world1/log.jsonl")
        if "eye_release_seconds" in r
    ]
    pilot = lines(A / "saccade_asking_maze/p1_world1/log.jsonl")
    oldchecks = []
    for a in [2500, 7500]:
        after = [(s["update"], s["sec_per_update"]) for s in pilot if s["update"] > a and "steps" in s]
        wait = after[0][0] - a
        oldchecks.append((after[0][1] - np.mean(np.array(after[1:100])[:, 1])) * wait)
    shadow = [s["eye_release_seconds"] for s in pilot if "eye_release_seconds" in s]
    release = sum(prior)
    monitor = np.mean(oldchecks) * 10
    out = dict(
        start=one,
        normal_short=mid,
        stress_short=high,
        stress_long=long,
        uniform_long=low,
        estimated_two_monitors=oldchecks,
        ten_monitors=monitor,
        old_release_seconds=release,
        four_prior_release_seconds=shadow,
    )
    for name, tearly, late, checks in [
        ("all_stress", high, long, release),
        ("active", one, long, release),
        ("late_uniform", one, low, 10 * np.mean(shadow)),
    ]:
        short = high if name == "all_stress" else mid
        estimate = 2500 * tearly + 10000 * short + 3125 * late
        out[name] = dict(
            training_hours=estimate / 3600,
            with_checks_hours=(estimate + checks + monitor) / 3600,
            slow_5pct=(estimate * 1.05 + checks + monitor) / 3600,
        )
    return out


if __name__ == "__main__":
    report = dict(chronology=training(), forecasts=forecast(), action=actuate(), price=clocks())
    (H / "ledger.json").write_text(
        json.dumps(report, default=lambda v: v.tolist(), allow_nan=False, indent=1) + "\n"
    )
    print(report["price"])
    print(report["action"]["return_mean"], report["action"]["exchange_count"])
