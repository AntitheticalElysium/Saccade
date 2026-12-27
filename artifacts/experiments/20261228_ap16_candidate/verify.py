"""Do not confuse the cost smoke's forced active eye with this real test."""

from pathlib import Path
import hashlib
import sys, json
import arm
from resume import fingerprint

HOME = Path(__file__).parent.resolve()


def guard(cfg, folder):
    latest = folder / "latest.pt"
    read = arm.inspect_state(cfg, latest)
    ids = [
        "model",
        "streams",
        "opt",
        "state",
        "record",
        "place",
        "cache",
        "carry",
        "cfg",
        "camera",
        "rng",
        "fixation_controller",
    ]
    checks = {n: fingerprint(read[n]) for n in ids}
    assert set(read["place"]) >= {"world", "camera_var", "point", "value"}
    assert len(read["camera"]["items"]) == 7
    assert read["fixation_controller"]["trace_rows"] == read["state"]["frames"]
    events = [json.loads(v) for v in (folder / "predictive_gaze.jsonl").read_text().splitlines()]
    tests = [v for v in events if "release_frames" in v]
    summary = []
    for row in tests:
        rates = row["readings"]
        follow = next((x for x in events[events.index(row) + 1 :] if "chunk_frames" in x), None)
        if follow is not None:
            assert (follow["served_version"] == row["served_version"]) and (
                (follow["learned_fraction"] > 0) == bool(row["served_version"])
            )
        summary.append(
            {k: row[k] for k in ["release_frames", "version", "served_version", "passed", "status"]}
            | dict(used=rates["census"]["kept"])
        )
    logs = [json.loads(v) for v in (folder / "log.jsonl").read_text().splitlines()]
    plain = [r for r in logs if "steps" in r]
    assert len(plain) == read["state"]["update"]
    assert all(v["retained_projections"] == ([0, 0] if v["steps"] == 64 else [64, 64]) for v in plain)
    assert [r["update"] for r in plain] == list(range(1, len(plain) + 1))
    stats = [r for r in logs if "monitor" in r]
    for r in stats:
        assert r["monitor"]["windows"] == cfg["p1"]["monitor"]["windows"]
        assert len(r["monitor"]["raw_token_statistics"]) == 3
        norms = r["encoder_grad_norms"]
        if norms:
            assert "location" in norms and "photometry" in norms
    if read["state"]["frames"] == cfg["p1"]["frames"]:
        assert [r["steps"] for r in plain] == [64] * 16 + [256] * 4
        assert len(tests) == len(stats) == 2
        assert latest.samefile(folder / "ckpt_02.pt")
    return checks, dict(
        releases=summary,
        training=plain,
        checks=stats,
        permissions={"posthoc_scale_in_training": False, "teacher_recommendations": False},
        trace=hashlib.sha256((folder / "predictive_gaze.bin").read_bytes()).hexdigest(),
        final_epoch=read["state"],
        signature=read["provenance"],
        retained=sum(v["retained_projections"][1] for v in plain),
        fixation_records=[
            {k: r[k] for k in ("learned_fraction", "version", "served_version", "head_updates", "labels")}
            for r in events
            if "chunk_frames" in r
        ],
        versions=read["fixation_controller"]["version"],
        ledger=read["place"]["world"].shape[1],
        sample_bytes=latest.stat().st_size,
        warmup_memory=max(r["peak_gib"] for r in plain),
    )


def test(label):
    cfg = arm.rehearse(label == "large")
    base = HOME / "run" / label
    a, rows = guard(cfg, base / "pieces")
    b, other = guard(cfg, base / "whole")
    keys = {k: a[k] == b[k] for k in a}
    train1, train2 = rows["training"], other["training"]
    ignored = {"peak_gib", "sec_per_update"}
    refire = lambda rr: [{k: x for k, x in v.items() if k not in ignored} for v in rr]
    same = dict(
        groups=keys,
        training=refire(train1) == refire(train2),
        checks=rows["checks"] == other["checks"],
        eye=rows["releases"] == other["releases"],
        log=(base / "pieces" / "predictive_gaze.jsonl").read_bytes()
        == (base / "whole" / "predictive_gaze.jsonl").read_bytes(),
        trace=rows["trace"] == other["trace"],
    )
    if label != "large":
        original = json.loads((HOME / "second_receipt.json").read_text())["continued"]
        baseline = [{k: x for k, x in v.items() if k != "retained_projections"} for v in train1]
        same["baseline_losses"] = refire(baseline) == refire(original["training"])
        same["baseline_trace"] = rows["trace"] == original["trace"]
        same["baseline_checks"] = rows["checks"] == original["checks"]
        # Read the original result as data, not as a compatible checkpoint.
        old = arm.torch.load(
            HOME / "run" / "second" / "pieces" / "latest.pt",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        differences = [k for k, v in a.items() if fingerprint(old[k]) != v]
        assert sorted(differences) == ["camera", "cfg"]
        assert (
            old["camera"]["format"] == old["cfg"]["implementation"]["method"] == "ordered-rgb-camera-review-1"
        )
        assert arm.METHOD == "ordered-rgb-camera-review-2"
        # Normalize only the two expected source labels for this separate
        # cross-version comparison. The actual restart check above is unmodified.
        camera = dict(old["camera"], format=arm.METHOD)
        before_cfg = dict(old["cfg"], implementation=dict(old["cfg"]["implementation"], method=arm.METHOD))
        same["baseline_camera_payload"] = fingerprint(camera) == a["camera"]
        same["baseline_settings"] = fingerprint(before_cfg) == a["cfg"]
        same["baseline_other_groups"] = len(differences) == 2
        rows["baseline_labels"] = [old["camera"]["format"], arm.METHOD]
    print(same)
    (HOME / (label + "_receipt.json")).write_text(
        json.dumps(dict(same=same, continued=rows, uninterrupted=other), allow_nan=False, indent=1) + "\n"
    )
    assert all(keys.values()) and all(v for v in same.values())


if __name__ == "__main__":
    test(sys.argv[1])
