"""Does the observed instruction tape during a 500-step imagination carry event timing?
Use only the recorded DEV goals and rewards. No physics, world evaluation or actor launch."""

from pathlib import Path
import subprocess
import json, hashlib, numpy as np

HOME = Path(__file__).resolve().parent
SRC = HOME.parent / "20261228_maze_dreams" / "reading.py"
DATA = Path.home() / ".cache" / "saccade_runs" / "20261223_maze_judge" / "raw"


def origin():
    # The updated reader no longer uses the future goals. Preserve the historical
    # measurement against the exact program it evaluated.
    return subprocess.check_output(
        ["git", "show", "4ecb2f26:" + str(SRC.relative_to(HOME.parents[2]))], cwd=HOME.parents[2]
    )


def run():
    program = origin()
    check = program.decode()
    assert "starts=(499,), steps=500" in check
    assert "standing=False" in check and "rec.asked[:, t if standing else u]" in check
    ens = []
    for g in range(2, 6):
        with np.load(DATA / f"raw-{g:05d}.npz") as d:
            for j in range(24):
                mat = lambda key: d[f"{j}_{key}"]
                if int(mat("size")) != 9:
                    continue
                goals = mat("goal")[499:1000]
                observed = mat("reward")[499:999] > 0.5
                changed = goals[1:] != goals[:-1]
                assert len(observed) == len(changed) == 500
                ens.append(
                    [
                        g,
                        j,
                        int(changed.sum()),
                        int(observed.sum()),
                        int((observed & changed).sum()),
                        int((changed[:-1] & observed[:-1]).sum()),
                    ]
                )
    total = np.array(ens)[:, 2:].sum(0)
    assert len(ens) == 48
    r = dict(
        code=hashlib.sha256(program).hexdigest(),
        walks=len(ens),
        frames=500 * len(ens),
        walks_with_changes=sum(k[2] > 0 for k in ens),
        changed=int(total[0]),
        rewards=int(total[1]),
        both=int(total[2]),
        both_before_last=int(total[3]),
    )
    print(r)
    (HOME / "mission.json").write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    run()
