"""Latest disturbance process. Separate identity from the earlier timing harness.
Exercise the controller, retained graph and revival without producing a launch decision."""

from pathlib import Path
import sys, json
from unittest.mock import patch

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import entry

sys.path.insert(0, str(HOME))
import verify
from entry import causal, arm
import check

assert Path(check.__file__).resolve().parent == Path(verify.__file__).resolve().parent == HOME


def train(label, op):
    assert label in ("held", "direct")
    assert op in ("cut", "restore", "continuous")
    # check.run asks for its template with a keyword. arm.validate also
    # checks both the full and the reduced template, keep them distinct.
    run = arm.variants.replacement(check.run, [('label == "large"', 'label == "direct"')])
    with patch.object(arm, "Engine", causal.Engine), patch.object(arm, "identity", entry.identity):
        run(label, op, 16 if op == "cut" else 20)


def verify_drill(label):
    full = label == "direct"
    base = HOME / "run" / label
    with patch.object(arm, "identity", entry.identity):
        a, one = verify.guard(arm.rehearse(full), base / "pieces")
        rhs = None if full else verify.guard(arm.rehearse(False), base / "whole")

    def rows(p, field):
        return [json.loads(s) for s in (base / p / field).read_text().splitlines()]

    records = rows("pieces", "predictive_gaze.jsonl")
    releases = [r for r in records if "readings" in r]
    assert len(releases) == 2
    assert one["retained"] == 256
    assert all(r["readings"]["census"]["kept"] == (720 if full else 32) for r in releases)
    assert all(z["learned_fraction"] == 0 for z in one["fixation_records"][:16])
    assert all(
        (abs(z["learned_fraction"] - 0.8) < 0.0001) == bool(releases[0]["served_version"])
        for z in one["fixation_records"][16:]
    )
    equal = {}
    if rhs is not None:
        b, two = rhs
        for k in a:
            equal[k] = a[k] == b[k]

        def training(r):
            return [
                {k: z for k, z in v.items() if k not in ("peak_gib", "sec_per_update")} for v in r["training"]
            ]

        equal["losses"] = training(one) == training(two)
        equal["trace"] = one["trace"] == two["trace"]
        equal["logs"] = records == rows("whole", "predictive_gaze.jsonl")
        equal["checks"] = one["checks"] == two["checks"]
        assert all(equal.values()), equal
    result = dict(
        label=label,
        digest=entry.proposal()["identity"],
        matched=equal,
        groups=a,
        ledgers=one,
        gate=releases,
        costs=[v["eye_release_seconds"] for v in rows("pieces", "log.jsonl") if "eye_release_seconds" in v],
    )
    (HOME / ("final_" + label + ".json")).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(label, equal, one["releases"], one["warmup_memory"], result["costs"])


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify_drill(sys.argv[2])
    else:
        train(*sys.argv[1:])
