"""Recheck the actual 4cf4db12 files with CPU noise on and throwaway game data.
This is read only with respect to AP and AW. None of the launch logic is run.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json, tempfile, hashlib
import recheck as R
import train as trainer
import play as player

X = R.X
assert Path(trainer.__file__).resolve().parent == R.S.A == Path(player.__file__).resolve().parent
files = [Path(m.__file__) for m in (player, trainer, X)]


def contents():
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def pending():
    with tempfile.TemporaryDirectory(prefix="test-", dir=R.HOME / "run") as name:
        root = Path(name)
        ck = root / "snapshot"
        ck.write_bytes(b"this actor")
        fixture = SimpleNamespace(rounds=[])
        src = root / "playing"
        src.mkdir()
        final = root / "round-02"
        with patch.object(trainer, "OWN", root):

            def check():
                return [player.played(final, ck), [v.name for v in trainer.rounds(fixture, ck)]]

            manifest = dict(actor=player.TR.file_sha256(ck), shards=[dict(file="games.pt")])
            for file in ("games.pt", "facts.pt", "reading.json"):
                (src / file).write_bytes(b"placeholder")
            (src / "manifest.json").write_text(json.dumps(manifest))
            before = check()
            src.rename(final)
            after = check()
            ck.write_bytes(b"other actor")
            other = check()
            ck.write_bytes(b"this actor")
            for f in ("games.pt", "facts.pt"):
                (final / f).unlink()
            removed = check()
            assert before == other == [False, []]
            assert after == [True, [final.name]]
            return dict(before=before, published=after, older_actor=other, postpublication_loss=removed)


if __name__ == "__main__":
    start = contents()
    validation = pending()
    parts = R.S.create(SimpleNamespace(device="cpu", smoke=True, checkpoint=None))
    ep = R.D.Episode("artifacts/maze_v2", 2, 23, 1000, "maze-v2:2:23")
    scores = R.replay(parts, ep, False)
    assert contents() == start and all(v["equal"] for v in scores["duplicate"].values())
    assert scores["color"]["command"]["peak"] > 1.0e-5
    report = dict(sources=start, validation=validation, replay=scores)
    (R.HOME / "latest.json").write_text(json.dumps(report, indent=1) + "\n")
    print(validation, scores["color"]["command"], flush=True)
