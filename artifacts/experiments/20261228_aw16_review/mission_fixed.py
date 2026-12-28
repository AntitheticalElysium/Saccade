"""Exercise the actual input-selection loop with a different request on every step.
Only the recorder and the model are replaced. No physics or inference in this test."""

from mission import SRC, HOME, origin
from types import SimpleNamespace as Box
from unittest.mock import patch
import ast, sys, hashlib, json, subprocess, numpy as np


class A(np.ndarray):
    def to(self, dev):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def byte(self):
        return self.astype("uint8")


def zero(*shape):
    return np.zeros(shape).view(A)


class Mock:
    def __init__(self, eps, dev):
        self.dev = dev
        self.cam = zero(1, 1001, 3)
        self.commands = zero(1, 1001)
        self.asked = np.arange(1001)[None].view(A)
        self.rewards = zero(1, 1001)

    def senses(self, t):
        return [t]

    def motion(self, t):
        return zero(1, 3)

    def camera(self, t):
        return zero(1), zero(1)

    def frame(self, t):
        return zero(1, 1, 1, 4)


def check(source):
    # Execute only the original functions for the loop and its three plans in this namespace.
    prog = ast.parse(source)
    keep = [
        n
        for n in prog.body
        if (
            isinstance(n, ast.Assign)
            and any(
                k.id in ("KINDS", "PUBLISHED", "PRACTICE", "PLANS", "HEADING")
                for k in ast.walk(n)
                if isinstance(k, ast.Name) and isinstance(k.ctx, ast.Store)
            )
        )
        or (isinstance(n, ast.FunctionDef) and n.name == "follow")
    ]
    records = []

    class Life:
        def __init__(self, *args):
            self.camera = (0, 0)

        def fork(self, steps, seed):
            self.start = self.at
            return self

        def see(self, t, foresee):
            self.at = t

        def recall(self, *args):
            pass

        def act(self, a):
            pass

        def dream(self, asked, **kw):
            records.append([self.start, int(asked[0])])
            return dict(drawn=zero(1, 1, 1, 3))

    ctx = dict(
        np=np, Recorded=Mock, FILM=1, against=lambda *a: [zero(1)] * 3, measured=lambda *a: {"val": zero(1)}
    )
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<mission-check>", "exec"), ctx)
    result = {}
    model = Box(belief=Box(memory_out=Box(weight=Box(device="cpu"))))
    with patch.dict(sys.modules, {"dream": Box(Life=Life)}):
        for kind, params in ctx["PLANS"].items():
            records.clear()
            ctx["follow"](model, {}, [1], 1, **params)
            assert len(records) == len(params["starts"]) * len(params["kinds"]) * params["steps"]
            result[kind] = dict(calls=len(records), later_instruction=sum(v != u for u, v in records))
    return dict(code=hashlib.sha256(source).hexdigest(), cases=result)


if __name__ == "__main__":
    # Subsequent experiments add other treatment arms. These counts apply only
    # to the original comparison and its reviewed correction.
    revision = subprocess.check_output(
        ["git", "show", "9b37a450:" + str(SRC.relative_to(HOME.parents[2]))], cwd=HOME.parents[2]
    )
    result = dict(historical=check(origin()), updated=check(revision))
    assert result["historical"]["cases"]["published"]["later_instruction"] == 2000
    assert all(d["later_instruction"] == 0 for d in result["updated"]["cases"].values())
    (HOME / "mission_fixed.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result)
