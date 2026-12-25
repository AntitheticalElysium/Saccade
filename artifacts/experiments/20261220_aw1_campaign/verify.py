"""CPU-only checkpoint, stream, mask and primary statistical arithmetic audit."""

from analysis import gather, trajectories, save, np, ROOT, RUN
from net import CK, torch
from pathlib import Path
import gc, hashlib, json, sys


def digest(f):
    with f.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def steps(opt):
    s = set(int(q["step"]) for q in opt["state"].values())
    assert len(s) == 1, s
    return s.pop()


def audit(tag):
    f = RUN / tag / "latest.pt"
    c = torch.load(f, map_location="cpu", mmap=True, weights_only=False)
    assert tag == c["tag"]
    log = json.loads((ROOT / (tag + ".json")).read_text())
    hist = log["steps"]
    assert c["history"] == hist and len(hist) == c["step"] == log["step"]
    k = c["step"]
    assert k == (625 if tag == "motors" else 256)
    b = bool(c["motor"])
    expect_frames = 25600000 + 2560000 * b + (0 if k == 625 else 262144)
    assert log["frames"] == c["state"]["frames"] == expect_frames
    update = 15625 + 625 * b + (256 if k == 256 else 0)
    assert c["state"]["update"] == steps(c["opt"]) == update
    for name, opt in c["policy_opt"].items():
        assert steps(opt) == update - 15625
        assert all(torch.isfinite(y).all() for y in c["motor"][name].values())
    assert all(torch.isfinite(y).all() for y in c["model"].values())
    batch = 4096 if k == 625 else 1024
    for i, item in enumerate(hist):
        assert item["k"] == i + 1 and item["frames"] == expect_frames - batch * (k - i - 1)
    summary = dict(
        sha256=digest(f),
        frames=expect_frames,
        world_steps=update,
        motor_steps=update - 15625 if b else 0,
        median_step=np.median([q["seconds"] for q in hist[5:]]).item(),
        peak_GiB=max(q["peak"] for q in hist),
        decisions=sum(row["n"][0] for row in hist),
        p95_seconds=float(np.quantile([q["seconds"] for q in hist[5:]], 0.95)),
    )
    if c["custom"] is not None:
        e = c["custom"]
        assert steps(e["eye_opt"]) == 1024 and all(torch.isfinite(y).all() for y in e["head"].values())
        summary.update(
            eye_steps=steps(e["eye_opt"]),
            sites=sum(row["nsites"] for row in hist),
            demos=sum(row["nexpert"] for row in hist),
            logit_replay=max(row["look_replay"] for row in hist),
        )
        if b:
            assert summary["demos"] == e["count"]
        for field in ["peakprob", "effect_rms", "motor_mse", "actual_scale", "predict", "eye_gradient"]:
            if field in hist[0]:
                q = np.array([h[field] for h in hist])
                summary[field] = [q[:32].mean().item(), q[-32:].mean().item()]
    s = c["streams"]
    tape = repr((s["queue"], s["cur"], s["uid"], s["t"], [q["n"] for q in hist]))
    summary["stream_digest"] = hashlib.sha256(tape.encode()).hexdigest()
    summary["teacher_digest"] = hashlib.sha256(repr([q.get("nexpert") for q in hist]).encode()).hexdigest()
    print(
        tag, summary["world_steps"], summary["stream_digest"][:7], summary.get("logit_replay", ""), flush=True
    )
    return summary


def main():
    modes = (
        "motors",
        "live_00",
        "live_10",
        "live_11",
        "live_01",
        "warm_00",
        "live_direct",
        "live_endpoint",
        "live_late",
        "ramp_11",
        "ramp_01",
    )
    ready = {}
    for k in modes:
        if not (ROOT / (k + ".json")).exists() or json.loads((ROOT / (k + ".json")).read_text())["step"] < (
            625 if k == "motors" else 256
        ):
            continue
        ready[k] = audit(k)
        gc.collect()
    assert len({v["stream_digest"] for k, v in ready.items() if k != "motors"}) <= 1
    # The teacher random tape depends on the starting update, AP1 versus AP1 plus the common motor training.
    for num in {q["world_steps"] for q in ready.values()}:
        assert len({q["teacher_digest"] for q in ready.values() if q["world_steps"] == num}) == 1
    if "--partial" in sys.argv:
        return
    assert len(ready) == len(modes)
    for k, val in [("raw", 1.4293768219788436), ("world", 1.4394144090509164)]:
        ref = json.loads((ROOT / "readouts96.json").read_text())["values"][k]
        assert abs(ref["log_all"]["estimate"][0] + val) < 1.0e-9
    for tag in ("ramp_01", "ramp_11", "warm_00"):
        x, y = [json.loads((ROOT / (name + ".json")).read_text())["steps"][0] for name in (tag, "live_00")]
        assert all(x[key] == y[key] for key in ("g1", "reward", "cont", "tsp", "peakprob", "drawprob"))
    verified = {}
    extra = (
        [
            "crossed",
            "transport_warm_00",
            "transport_live_00",
            "events",
            "events_second",
            "preference",
            "preference_second",
        ]
        if "--end" in sys.argv
        else []
    )
    for mode in (
        "motor_samples",
        "motor_games",
        "second_games",
        "ramp_samples",
        "ramp_games",
        "eyes_samples",
        "full_choices",
        "cross_samples",
        "cross_games",
        "gaze_detail",
        "pooled_games",
        "temp_samples",
        "temp_games",
        "readouts96",
        "temperature_games",
        "full_motors",
        "motors_acuity",
        "ramp_01_acuity",
        "ramp_11_acuity",
        "live_00_acuity",
        "live_10_acuity",
        "perturb_samples",
        "perturb_games",
        "archive_games",
        "archive_demo",
        *extra,
    ):
        d = json.loads((ROOT / f"{mode}.json").read_text())
        x = np.load(ROOT / f"{mode}.npz")
        assert len(set(x["ep"].flatten())) == (
            96 if mode == "readouts96" else 640 if mode == "pooled_games" else 320
        )
        pool = {}
        for a, vals in d["values"].items():
            pool[a] = {}
            for name, inner in vals.items():
                total, count = x[a + "__" + name].sum(0)
                mu = total / count
                assert count == inner["n"] and abs(mu - inner["estimate"][0]) < 1.0e-9
                pool[a][name] = mu
        count = 0
        for label, row in d["comparisons"].items():
            keys = ("11", "10", "01", "00") if label == "interaction" else label.split("_minus_")
            for name, v in row.items():
                assert abs(sum(w * pool[k][name] for k, w in zip(keys, [1, -1, -1, 1])) - v[0]) < 1.0e-9
                count += 1
        verified[mode] = count
    assert not set(np.load(ROOT / "second_games.npz")["ep"]) & set(np.load(ROOT / "motor_games.npz")["ep"])
    flips = {}
    for tag in [
        "motors",
        "live_direct",
        "live_endpoint",
        "live_late",
        "live_00",
        "live_10",
        "ramp_11",
        "ramp_01",
        "warm_00",
    ]:
        z = gather("samples_" + tag)
        flips[tag] = [int(z["site_replay_flip"].sum()), len(z["site_replay_flip"])]
        if tag not in ("live_direct", "live_late"):
            assert flips[tag][0] == 0
    # Independent scalar recomputation from raw action rewards, with termination inside the sum.
    scores = {}
    for group, scorefile in [
        ("motors", "motor_games"),
        ("second", "second_games"),
        ("live_00", "ramp_games"),
        ("live_10", "ramp_games"),
        ("ramp_11", "ramp_games"),
        ("ramp_01", "ramp_games"),
        ("warm_00", "temp_games"),
    ]:
        tab = json.loads((ROOT / (scorefile + ".json")).read_text())["values"]
        for policy in ("prior", "post", "revise") if group in ("motors", "second") else ("revise",):
            z = gather("games_" + group + "_" + policy)
            r = []
            for rewards, dead in zip(z["reward"], z["done"]):
                value = 0.0
                for j, (reward, terminal) in enumerate(zip(rewards, dead)):
                    value += float(reward) * 0.997**j
                    if terminal:
                        break
                r.append(value)
            key = policy if group in ("motors", "second") else (group if group == "warm_00" else group[-2:])
            assert abs(tab[key]["discounted"]["estimate"][0] - np.mean(r)) < 1e-8
            scores[group + "_" + policy] = float(np.mean(r))
    save(
        "verified",
        dict(
            base=digest(CK),
            checkpoints=ready,
            contrasts=verified,
            offline_replay_flips=flips,
            raw_returns=scores,
        ),
    )


if __name__ == "__main__":
    main()
