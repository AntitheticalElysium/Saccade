"""The judge's files and their hashes (the mazes themselves, not their collector, which goes on to make others). `python freeze.py` writes frozen.json; `python freeze.py check` fails if anything moved."""
import hashlib, json, sys
from pathlib import Path

RUN, HERE = Path.home() / ".cache/saccade_runs/20261223_maze_judge", Path(__file__).resolve().parent
FILES = [HERE / f for f in ("panel.py", "blind.py", "judge.py")] + [RUN / "panel" / f for f in ("dev.npz", "dev-blind.npz")] + \
        [RUN / "raw" / f"raw-{g:05d}.npz" for g in range(2, 6)]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


now = {p.name: sha(p) for p in FILES}
if sys.argv[1:] == ["check"]:
    moved = [k for k, v in json.loads((HERE / "frozen.json").read_text()).items() if now.get(k) != v]
    sys.exit(f"MOVED: {moved}" if moved else 0)
(HERE / "frozen.json").write_text(json.dumps(now, indent=1) + "\n")
