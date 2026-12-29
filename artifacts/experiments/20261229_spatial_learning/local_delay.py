"""Pure movement objective with the exact same local estimator and data, adding delayed credit to risk only."""

from base29 import replacement, torch, sha
import metric29 as M
import positive29 as A
from unittest.mock import patch
import eligible29 as E
import sys, json

steps = replacement(
    A.steps,
    [
        ("    out = []", "    out = []\n    history=[]"),
        (
            "        part = section(obs, t, t + 64)",
            """        previous=h.path
        if t>0 and not test:
            previous.requires_grad_()
        part = section(obs, t, t + 64)""",
        ),
        (
            "            (0.01 * loss).backward()",
            """            tape,gap=E.trace(head,part["body"],blank,pred.risk)
            assert float(gap)<1.e-8
            (0.01 * loss).backward()
            if t>0:
                E.add(head,history,previous.grad)
            history.append(tape)""",
        ),
    ],
    E=E,
)


def go(seed):
    execute = replacement(
        A.main,
        [
            ('key = f"pressure_{name}_{seed}"', 'key = f"period_owed_{seed}"'),
            ("save(key, doc)", "doc.update(credit=credit)\n                save(key, doc)"),
        ],
        credit=[sha(__file__), sha(E.__file__), sha(M.__file__)],
        steps=steps,
    )
    with patch.object(M.B, "Estimate", M.build("period")), patch.object(M.B, "clock", M.ORG):
        execute(["all"], seed)
    a = json.loads((A.HERE / f"period_owed_{seed}.json").read_text())
    b = json.loads((A.HERE / f"phase_period_{seed}.json").read_text())
    assert a["spec"] == b["spec"] and a["source"] == b["source"]
    for mode in ("clean", "good", "poor"):

        def get(x):
            v = x["trace"]["120"][mode]["all"]["mean"][-1]
            return (round(v[1], 5), round(v[3], 5))

        print(mode, get(b), get(a), flush=True)


if __name__ == "__main__":
    for seed in sys.argv[1:]:
        go(int(seed))
