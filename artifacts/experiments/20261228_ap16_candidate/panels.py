"""Read out the complete monitor and gate drill. Preserve the actual decisions."""

from pathlib import Path
from verify import guard
import arm
import json

here = Path(__file__).resolve().parent


def inspect():
    path = here / "run/large/pieces"
    cfg = arm.rehearse(True)
    groups, r = guard(cfg, path)
    get = lambda name: [json.loads(z) for z in (path / name).read_text().splitlines()]
    times = [v["eye_release_seconds"] for v in get("log.jsonl") if "eye_release_seconds" in v]
    gates = [v for v in get("predictive_gaze.jsonl") if "readings" in v]
    assert all(g["readings"]["census"] == dict(episodes=48, too_short=0, roots=720, kept=720) for g in gates)
    assert all(v["monitor"]["windows"] == 2000 for v in r["checks"])
    assert (
        cfg["fixation"]["predictive_eye"]["release"] == arm.recipe()["fixation"]["predictive_eye"]["release"]
    )
    assert cfg["p1"]["monitor"] == arm.recipe()["p1"]["monitor"]
    gate = cfg["fixation"]["predictive_eye"]["release"]
    result = dict(
        integration="cold, compressed world and bootstrap, original full qualification and G1 panels",
        controller=gate,
        measured_seconds=times,
        decisions=gates,
        groups=groups,
        peaks=[
            json.loads(p.read_text())["device_peak"]
            for p in (path / "cut.json", path / "restore.json")
            if p.exists()
        ],
        state=r,
    )
    assert len(times) == len(gates) == len(result["peaks"]) == 2
    (here / "full_panel.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print("gross times", times, "peak", result["peaks"], "g1", [v["monitor"]["g1"] for v in r["checks"]])
    print("eye", r["releases"], "projections", r["retained"])


if __name__ == "__main__":
    inspect()
