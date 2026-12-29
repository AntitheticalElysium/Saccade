"""One-off, disjoint work split for the same fixed 72-walk experiment.
Run only after a CPU becomes available. The main loop already validates and skips cached
output. No new parameters, new conditions or outcome-dependent sampling.
"""

import json
from unittest.mock import patch
import admission as A

# The primary process visits these 72 in order. Claim only the last 24, in descending
# order. Keep three whole walks between the two readers, stopping early if necessary.
groups = A.forecast.ORDER[24:]
assert len(groups) == 72 and len(set(groups)) == 72
target = list(reversed(groups[-24:]))
original = A.file
start = {k: original(*v, A.ARMS[0]) for k, v in enumerate(groups)}
tally = []


class Joined(Exception):
    pass


def choose(g, j, arm):
    i = groups.index((g, j))
    assert i >= 48 and (g, j) in target
    # When the other process reaches the buffer, leave it the rest.
    if start[i - 3].is_file():
        raise Joined()
    dst = original(g, j, arm)
    if not dst.exists():
        tally.append((g, j, arm))
    return dst


if __name__ == "__main__":
    with patch.object(A, "file", choose):
        try:
            A.run(target, list(range(len(A.ARMS))))
        except Joined:
            print("The forward worker can finish the remaining walks.", flush=True)
    print("computed", len(tally), flush=True)
    for g, j, arm in tally:
        assert original(g, j, arm).exists()
    (A.HERE / "tail_ledger.json").write_text(json.dumps(tally) + "\n")
