"""Correct the scoring-only advanced indexing, retaining the exact eight trained checkpoints.
The original estimator and its checked source script remain untouched.
"""

import student_vectors as S
from variants import replacement
import torch, sys


def run(actions):
    source = 'data["pose"][:, P, None, 2]'
    target = 'data["pose"][:, P][..., 2, None]'
    # In the first version the separated integer indices transposed walk and time.
    # The two faulty lines were in scoring only, after all eight valid fits had closed.
    prediction = replacement(S.predicted, [(source, target)])
    grade = replacement(S.read, [(source, target)], predicted=prediction)
    recovery = replacement(S.switches, [("predicted(data,", "inference(data,")], inference=prediction)
    with torch.no_grad():
        for name in actions:
            if name == "switch":
                recovery()
            else:
                assert name in ("dev", "extra")
                grade(name)


if __name__ == "__main__":
    run(sys.argv[1:])
