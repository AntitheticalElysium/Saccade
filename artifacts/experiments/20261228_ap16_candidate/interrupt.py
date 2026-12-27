"""Simulate writes after a saved checkpoint in the disposable 16-update trial only."""

from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
d = HERE / "run" / "trial" / "pieces"


def exercise():
    cut = json.loads((d / "cut.json").read_text())
    assert cut["state"] == dict(update=16, frames=16384, next_ckpt=2)
    assert (
        (d / "latest.pt").exists() and not (d / "restore.json").exists() and not (d / "ckpt_02.pt").exists()
    )
    rows = [json.loads(row) for row in (d / "log.jsonl").read_text().splitlines()]
    assert rows[-1]["checkpoint"] == 1 and "monitor" in rows[-1]
    with (d / "log.jsonl").open("a") as f:
        f.write(json.dumps(dict(update=17, partial=True)) + "\n")
    trace = d / "predictive_gaze.bin"
    assert trace.stat().st_size == 16384 * 17
    with trace.open("ab") as f:
        f.write(b"cancelled vision data")
    with (d / "predictive_gaze.jsonl").open("ab") as f:
        f.write(b'{"cancelled":true}\n{"torn"')
    print("Extra learner record and interrupted eye records added to private trial only.")


if __name__ == "__main__":
    exercise()
