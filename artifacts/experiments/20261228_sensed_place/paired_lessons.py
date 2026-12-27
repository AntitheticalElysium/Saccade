"""Use the same independent geometric label set and ordering for every recovery condition."""

import json
import sys
import numpy as np
from score_combined import grade, ratios
from matched import D, NAMES, FIXTURE
from grade import ci


def main(names):
    scores = {}
    for learner in names:
        tests = FIXTURE + (
            ("estimated-2-foreign", "clean-2-foreign") if learner in ("cue", "variance") else ()
        )
        measurements, den = grade(prefix="matched-" + learner, inputs=tests)
        assert len(measurements) == len(tests) + 2
        scores[learner] = measurements
    contrasts = {}
    for a in names:
        for b in names:
            if a == b:
                continue
            contrast = contrasts[a + " minus " + b] = {}
            for key in FIXTURE:
                v, y = scores[a][key]
                w, z = scores[b][key]
                contrast[key] = dict(address=ratios(v - w, den), metric=ci(y - z))
                for k in ("estimated-dead", "clean-dead"):
                    for s, t in zip(scores[a][k], scores[b][k]):
                        np.testing.assert_array_equal(s, t)
    if len(names) > 1:
        (D.HOME / ("versus-" + "-".join(names) + ".json")).write_text(
            json.dumps(contrasts, allow_nan=False, indent=1, default=lambda v: v.item()) + "\n"
        )


if __name__ == "__main__":
    main(sys.argv[1:] or list(NAMES))
