"""Run the staged checkpoint drill under an isolated optimization combination.
All checkpoint files live in a temporary directory. The parent has no GPU tensors.
"""

from pathlib import Path
import sys
import installation
import json
import tempfile
import subprocess

from runtime import check, save, torch, OUT, FAST, configuration
import card
from resume import fingerprint


def child(opt, folder, index):
    check()

    assert opt == installation.SCORE
    card.provenance = installation.pin
    card.configuration = lambda: installation.mark(configuration())

    def enter(mode):
        assert mode == FAST
        return installation.chosen(opt)

    card.install = enter
    card.short(folder, index)


def compare(tag, options):
    ends = []
    logs = []
    with tempfile.TemporaryDirectory(dir=OUT, prefix="restore-") as lab:
        for name, steps in [("partial", [4, 5]), ("whole", [5])]:
            folder = Path(lab) / name
            for n in steps:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "child",
                        options,
                        str(folder),
                        str(n),
                    ],
                    check=True,
                )
            rows = [json.loads(t) for t in (folder / "log.jsonl").read_text().splitlines()]
            logs.append(next(q for q in rows if "steps" in q and q["update"] == 5))
            now = torch.load(folder / "latest.pt", weights_only=False, map_location="cpu", mmap=True)
            ends.append({k: fingerprint(now[k]) for k in ("rng", "state", "streams")})
            del now
        equality = json.loads((Path(lab) / "partial" / "restored.json").read_text())
    delta = {
        n: abs(logs[0][n] - logs[1][n]) / max(1.0e-8, abs(logs[1][n]))
        for n in ("g1", "movement", "distance", "cont", "reward", "grad_norm", "tsp", "rec")
    }
    r = dict(
        mode=options, loaded=equality, next_relative=delta, common_experience=ends[0] == ends[1], replays=logs
    )
    save(tag, r)
    print(tag, options, equality, delta, ends[0] == ends[1], flush=True)
    assert all(equality.values()) and max(delta.values()) < 0.01 and ends[0] == ends[1]


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
    else:
        compare(*sys.argv[1:])
