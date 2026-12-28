"""Frozen read of the last, resumable AP1.6. Its format differs from the evaluation-only snapshots."""

from pathlib import Path
from unittest.mock import patch
import sys
import terminal as T
from variants import replacement

FINAL_SHA = "cd72c601da43802fda775b09b9d99de08503f623c98c86d6390b060f839e73e5"


def final_snapshot(k):
    assert k == 10
    path = T.N.ROOT / "artifacts/saccade_ap16_maze/p1_world1/ckpt_10.pt"
    assert T.N.sha(path) == FINAL_SHA
    return reader(k)


# The intermediate checkpoint rule remains in native.py. Substitute only the required
# file-format assertion, with all frame, architecture, manifest and source checks kept.
reader = replacement(
    T.N.network,
    [
        (
            'ck["evaluation_only"]',
            '(not ck.get("evaluation_only",False) and {"streams","opt","place","rng"}.issubset(ck) and ck["state"]["update"]==15625)',
        )
    ],
)
original = T.names


def names(meta, eye):
    return dict(**original(meta, eye), loader=T.N.sha(Path(__file__)))


if __name__ == "__main__":
    assert sys.argv[1] in ("all", *T.MOODS)
    with patch.object(T.N, "network", final_snapshot), patch.object(T, "names", names):
        T.run(sys.argv[1])
