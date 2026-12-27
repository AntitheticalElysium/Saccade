"""No-go preflight. All observations, time and outputs are for the experiment only."""

from pathlib import Path
import sys, json, os

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261228_maze_clock"))
import quiet

if __name__ == "__main__":
    quiet.start()
sys.path.insert(0, str(HERE))
import arm
from resume import fingerprint


def run(label, phase, updates):
    assert label in ("first", "second", "long", "large", "start", "held", "direct", "trial", "stage")
    assert phase in ("cut", "restore", "continuous", "smoke")
    root = HERE / "run" / label / ("whole" if phase == "continuous" else "pieces")
    cfg = arm.rehearse(full_checks=label == "large")
    latest = root / "latest.pt"
    if phase == "restore":
        assert latest.exists()
        arm.inspect_state(cfg, latest)
    else:
        assert not latest.exists()
    assert 0 < int(updates) <= 20
    arm.train(cfg, root, int(updates))
    sample = arm.inspect_state(cfg, latest)
    reading = sample["fixation_controller"]
    result = dict(
        state=sample["state"],
        eye={
            k: reading[k]
            for k in ("initialized", "version", "served_version", "trace_rows", "updates", "labelled")
        },
        device_peak=arm.torch.cuda.max_memory_allocated() / 2**30,
    )
    print("end of test", result, flush=True)
    (root / (phase + ".json")).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "cpu":
        arm.validate(arm.rehearse())
        arm.validate(arm.recipe())
        f = arm.bind(arm.Engine())
        print("configuration, source identity, replacements verified", f)
    else:
        run(*sys.argv[1:])
