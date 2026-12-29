"""Falsify the AW1.6 runner assumptions without touching any launch, real save, or game.
The command race is tested with a sentinel-only temporary rehearsal and no executable GPU path.
"""

import sys, tempfile, subprocess, fcntl, json, difflib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from collections import Counter, defaultdict
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
A = ROOT.parent / "20261228_aw16_motor"
RUN = ROOT / "run"
sys.path.insert(0, str(A))
from aw16 import D, settings, SET
import lessons
import play
import train

assert Path(train.__file__).parent == A and not torch.cuda.is_available()


def early_lock(src):
    s = src.splitlines(keepends=True)
    i = next(i for i, v in enumerate(s) if "rm -rf run/rehearsal" in v)
    assert "exec 8>run/lock" in s[i + 1] and "flock -n 8" in s[i + 2]
    s.insert(i + 2, s.pop(i))
    return "".join(s)


def held(src, folder):
    # Copy only its header, stop after the lock. Replace cleanup by an observer.
    stop = "exec >>"
    assert src.count(stop) == 1
    part = src.split(stop)[0]
    part = part.replace("rm -rf run/rehearsal", "echo would-clear > run/intent")
    assert "rm -" not in part and "python" not in part
    f = folder / "launch.sh"
    f.write_text(part + "exit 27\n")
    (folder / "run").mkdir()
    with (folder / "run/lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        p = subprocess.run(["bash", str(f), "rehearse"], capture_output=True, text=True, timeout=3)
        assert p.returncode == 1 and "already running" in p.stdout
    return (folder / "run/intent").exists()


def markers(folder):
    # What if a round is missing or a partial marker survives? Use only a fresh temporary tree.
    future = folder / "round-08"
    future.mkdir()
    (future / "manifest.json").write_text('{"shards":[{"file":"games.pt"}]}')
    state = SimpleNamespace(rounds=[])
    with (
        patch.object(train, "OWN", folder),
        patch.object(play, "OWN", folder),
        patch.object(play, "made", side_effect=AssertionError("model launch")),
    ):
        found = list(train.rounds(state))
        assert found == [future]
        r = play.own_round(8)
        assert r is None
    return dict(future_returned=found == [future], missing_game_skipped=not (future / "games.pt").exists())


def timing(base):
    cfg = settings()
    eps = D.load_split(cfg)["train"]
    n, p = cfg["data"]["streams"], cfg["data"]["context_prefix"]
    m = SET["own_games"]
    assert len(eps) == 2880 and n == 16 and m["steps"] == 1000 and all(e.T == 1000 for e in eps)
    count = Counter()
    when = defaultdict(list)
    facts = dict(
        teach=torch.zeros(1000, 3, dtype=torch.uint8),
        colours=torch.eye(3),
        goal=torch.zeros(1001, dtype=torch.long),
        touched=torch.zeros(1000, dtype=torch.uint8),
    )

    def known(self, w):
        return {k: v.numpy() for k, v in facts.items()}

    def gather(eps, recs, sensor):
        q = np.array([[(-1, -1, 0) if r is None else r[:3] for r in line] for line in recs])
        return dict(
            world=q[:, :, 1],
            ts=q[:, :, 2],
            idx=q[:, :, 0],
            felt=np.zeros((*q.shape[:2], 6)),
            reward=np.zeros(q.shape[:2]),
        )

    emp = dict(rewards=torch.zeros(1000))
    nown = len(eps)
    # All clips have exactly the same length. Only queue timing is the question here.
    with (
        patch.object(lessons.Lessons, "known", known),
        patch.object(D, "gather", gather),
        patch.object(D, "episode_fields", lambda ep: emp),
    ):
        streams = lessons.Lessons(eps, n, p, 1, None, cfg["data"]["corpora"])
        streams.load_state(D.Streams.state(streams))
        for index in range(1, 1 + cfg["motor"]["frames"] // 1024):
            q = streams.next(64)
            x = q["idx"][:, p:]
            assert x.shape == (16, 64) and x.min() >= 0
            count["observations"] += x.size
            count["own_observations"] += int((x >= nown).sum())
            count["own_commands"] += int(((x >= nown) & (q["ts"][:, p:] < 1000)).sum())
            for w in np.unique(x[x >= nown]):
                when[int(w)].append(index)
            if index % m["every"] == 0 and index <= m["rounds"] * m["every"]:
                d = base / f"round-{index // m['every']:02d}"
                d.mkdir()
                torch.save([facts] * m["games"], d / "facts.pt")
                streams.join(d, m["reads"])
    assert len(when) == m["games"] * m["rounds"]
    count.update(
        dict(
            rounds=len(streams.rounds),
            first=min(min(x) for x in when.values()),
            last=max(max(x) for x in when.values()),
            unique_games=len(when),
        )
    )
    assert count["own_observations"] == len(when) * 1001 * m["reads"]
    return dict(**count, own_share=count["own_observations"] / count["observations"])


def main():
    original = (A / "launch.sh").read_text()
    changed = early_lock(original)
    name = str((A / "launch.sh").relative_to(ROOT.parents[2]))
    (ROOT / "early_lock.patch").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True), changed.splitlines(True), "a/" + name, "b/" + name
            )
        )
    )
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        path = Path(tmp)
        output = {}
        for v, name in [(original, "stock"), (changed, "reordered")]:
            w = path / name
            w.mkdir()
            output[name] = held(v, w)
        assert output == dict(stock=True, reordered=False)
        output["replay"] = markers(path)
        (path / "queue").mkdir()
        output["schedule"] = timing(path / "queue")
    print(json.dumps(output), flush=True)
    (ROOT / "boundary.json").write_text(json.dumps(output, indent=1) + "\n")


if __name__ == "__main__":
    main()
