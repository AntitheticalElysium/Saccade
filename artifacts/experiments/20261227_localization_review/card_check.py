"""Run the staged device checks exactly once. Redirect only their measurement file."""

import sys
import time
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
A = H.parent / "20261227_ap16_mazes"
sys.path.insert(0, str(A))
import card  # noqa: E402

assert Path(card.__file__).resolve() == A / "card.py"
assert card.ROOT == H.parents[2]
assert sys.argv[1] in ("agree", "restart", "price")
card.NOTE = H / "card.json"
if __name__ == "__main__":
    label = sys.argv[1]
    print(label, time.ctime(), flush=True)
    start = time.monotonic()
    getattr(card, label)()
    t = time.monotonic() - start
    data = dict(
        elapsed=t,
        mode=card.FAST,
        sources={
            k: hashlib.sha256((A / k).read_bytes()).hexdigest()
            for k in ("card.py", "package.json", "base.py", "build.py", "run.py")
        },
    )
    (H / f"measurement_{label}.json").write_text(json.dumps(data, indent=1) + "\n")
    print("passed", label, round(t, 2), flush=True)
