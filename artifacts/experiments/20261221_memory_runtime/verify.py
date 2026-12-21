"""Recount the primary comparisons and validate temporal and geometry controls."""

from pathlib import Path
from collections import Counter
import numpy as np, json, hashlib

R = Path(__file__).resolve().parent
C = R / "run"
p = R.parent / "20261221_phase5"


def read(k):
    return json.loads((R / f"{k}.json").read_text())


def eq(a, b):
    np.testing.assert_allclose(a, b, rtol=2.0e-7, atol=1.0e-9)


def digest(src):
    with src.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def main():
    out = {}
    x = read("origin_counts")
    z = np.load(R / "origin_events.npz")
    for mode in ["train", "forecast", "ind0", "ind1", "phase2_judge"]:
        assert len(z[mode + "_truth"]) == x[mode]["respawns"]
        assert int((z[mode + "_truth"] != 0).any(1).sum()) == x[mode]["shifted"]
    assert sum(x[k]["shifted"] for k in ("train", "forecast")) == 376
    assert sum(x[k]["respawns"] for k in ("train", "forecast")) == 6467
    assert not any(q["unanchored"] or q["has_excluded"] for q in x["selection"].values())
    assert sum(q["total"] for q in x["selection"].values()) == 1532
    out["origin"] = read("origin_read")["moved"]["n"]
    origin = np.load(R / "origin_read.npz")
    data = np.load(C / "pose.npz")
    later = data["length"] > 9
    assert len(origin["t"]) == int((later & np.isin(data["w"], data["ids"])).sum())
    out["total_eligible_resets"] = int(later.sum())
    for tag, mask in [("moved", origin["moved"]), ("false", ~origin["moved"] & origin["adjusted"])]:
        for key, row in read("origin_read")[tag]["arms"].items():
            eq(row["mse"], origin[key][mask].mean(dtype=float))
    out["effect_including_unaffected"] = {
        k: float((origin[k] - origin["home"]).sum(dtype=float) / later.sum())
        for k in ["legacy", "sensors", "oracle"]
    }
    ages = read("time_scores")
    samples = np.load(R / "time_scores.npz")
    count = 0
    for split, r in ages.items():
        n = 24 if split == "main" else 48
        w = np.random.default_rng(787987).multinomial(n, np.full(n, 1 / n), 10000)
        for label, cohorts in r.items():
            for key, t in cohorts.items():
                v = samples[split + "_" + label + "_" + key]
                assert len(v) == n
                eq(v.mean(), t["mean"])
                eq(np.percentile(w @ v / n, [2.5, 97.5]), t["ci"])
                count += 1
    out["time_checks"] = count
    assert max(read("table_parity").values()) < 1e-5
    schedules = []
    results = {}
    for name in ("reference", "ramp"):
        h = [json.loads(l) for l in (C / name / "loss.jsonl").read_text().splitlines()]
        assert len(h) == 411
        schedules.append([(t["update"], t["ids"], t["t"], t["L"]) for t in h])
        assert all(np.isfinite(t["grad"]) for t in h)
        scores = Counter()
        for t in h:
            for k in t["ids"]:
                scores[k] += t["L"]
        assert len(scores) == 216 and set(scores.values()) == {768}
        results[name] = dict(
            sha256=digest(C / name / "final.pt"),
            n=len(h),
            active=sum(t["seconds"] for t in h),
            mean_g1=np.average([t["losses"]["g1"] for t in h], weights=[t["L"] for t in h]),
        )
    assert schedules[0] == schedules[1]
    out["fits"] = results
    cases = np.load(p / "cases.npz")
    a = np.load(R / "adapted.npz")
    f = read("adapted")
    stamp = np.load(R / "trace.npz")
    np.testing.assert_array_equal(a["ramp_scored"], stamp["intact"])
    for tag, key in [("change", 0), ("ordinary", 2), ("sleep", 2), ("occluded", 0), ("stable", 0)]:
        mask = cases["kind"] == tag
        u, v = [a[t][mask, key].mean() for t in ("ramp_scored", "reference_independent")]
        row = f["ramp_scored-vs-reference_independent"][tag]
        eq([u, v], [row["current"], row["ref"]])
        d = row["difference"]
        eq(u / v - 1 if key == 2 else u - v, d.get("value", d.get("mean")))
    for i, u in enumerate(stamp["time"].reshape(96, 32)):
        assert len(set(u)) == 32 and not np.isin(u, cases["t"][cases["world"] == 216 + i]).any()
    for k, v in read("trace")["extra"].items():
        a, b = k.split("-vs-")
        eq(stamp["extra_" + a].mean() / stamp["extra_" + b].mean() - 1, v["delta"])
    out["additional"] = int(stamp["time"].size)
    out["uniform_views"] = int((cases["kind"] == "ordinary").sum())
    assert np.isfinite(stamp["incorrect"]).all()
    for name in ["guard-vs-clean", "reduced-vs-packcheck", "mirror-vs-poly", "packcheck-vs-poly"]:
        entry = read("changes")[name]
        assert entry["matched"] and entry["same_steps"] and entry["identical"]
    raw = np.load(R / "qa_fused_comparison.npz")
    scores = read("qa_fused_comparisons")
    for tag in raw:
        a, b = raw[tag]
        assert a.shape == (24, 7)
        eq(a[:, 0].mean() / b[:, 0].mean() - 1, scores[tag]["g1"]["relative_except_joint"])
        eq((a[:, 4:6] - b[:, 4:6]).sum(-1).mean(), scores[tag]["joint"]["relative_except_joint"])
    out["live_tests"] = len(raw.files)
    assert read("release_reused")["identical"]
    assert read("release_reused")["readings"] == read("release")["now"]
    resume = read("resume_save")
    assert resume == read("resume_replay")
    assert len(resume["profile"]) == 7 and len(resume["measurements"]) == 2
    assert resume["later_deaths"] > 0 and all(x["labels"] for x in resume["measurements"])
    out["resume"] = {k: resume[k] for k in ["observations", "history_deaths", "later_deaths"]}
    clock = read("clock")
    charge = (10 * read("release_reused")["seconds"] + 40 * read("monitor64")["elapsed"] + 120) / 3600 + sum(
        row["extra"] for row in read("input_clock")["loader"].values()
    )
    eq(charge, clock["overhead"])
    out["clock"] = {}
    stages = read("schedule")["stages"]
    frames = 0
    for group in ["mixed", "persistent"]:
        for name, result in clock[group].items():
            label = (
                "repeat-mixed-{}-41849"
                if name == "repeat"
                else "fast-" + group + "-{}-" + name.split("-")[-1]
            )
            training = 0
            for i, phase in enumerate(["shadow", "short", "long"]):
                times = read(label.format(phase))["history"]
                assert len(times) == (10 if i == 2 else 39)
                if name != "repeat":
                    frames += len(times) * 16 * (256 if i == 2 else 64)
                stage = stages[i]
                for active, steps in [(True, stage["teach"]), (False, stage["count"] - stage["teach"])]:
                    if steps:
                        training += steps * np.mean(
                            [v["total"] for v in times[1:] if bool(v["labels"]) == active]
                        )
            eq(training / 3600 + charge, result["ordinary"])
            out["clock"][name] = result["ordinary"]
    assert frames == clock["sample_count_primary"] == 483328
    for name in ("kernel", "kernel_poly"):
        files = read(name)
        assert len(files) == 6
        out[name] = dict(
            peak_cases=max(v["pairs"] for v in files),
            max_float=max(fig["errors"]["output"]["rel"] for fig in files[:4]),
            max_bfloat=max(fig["errors"]["output"]["rel"] for fig in files[4:]),
        )
    print(out)
    (R / "audit.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
