"""Only add old local gradients to the path-scale head. No older hidden-state derivatives."""

import json
import sys
import weakref
from unittest.mock import patch
from base29 import HERE, torch, sha, save
import core29 as C
import training29 as T
import eligible29 as E


class Engine(C.Engine):
    def __init__(self, arm):
        super().__init__(arm)
        # Each entry lasts one uninterrupted walk. Nothing is needed on a group-boundary restart.
        self.history = weakref.WeakKeyDictionary()

    def forward(
        self,
        context,
        data,
        start,
        length,
        update,
        boot,
        intervention="full",
        backward=True,
        divisor=1,
        tap=None,
    ):
        assert self.arm.teach and self.arm.visual and self.arm.mode == "active"
        assert backward and intervention == "full"
        mem, path = context[0], context[-1].path
        assert not path.requires_grad
        if not start:
            assert mem not in self.history and path.shape[1] == 0
            self.history[mem] = []
        else:
            path.requires_grad_(True)
        parts = self.history[mem]
        assert sum(x[0][0].shape[1] for x in parts) == start
        held = []

        def stamp(bridge, terms, objective):
            if tap is not None:
                tap(bridge, terms, objective)
            held.append(E.trace(self.head, bridge.data["body"], bridge.heard, bridge.update.risk))

        carry, logs = super().forward(
            context, data, start, length, update, boot, intervention, backward, divisor, stamp
        )
        assert len(held) == 1
        factors, err = held.pop()
        if start:
            # path.grad includes the same divisor and ordinary loss weights as all other parameters.
            assert path.grad is not None
            extra = E.add(self.head, parts, path.grad)
        else:
            extra = err.new_zeros(())
        parts.append(factors)
        torch._assert_async((err < 1.0e-6).all(), "emission differs from the one rated")
        logs.update(deferred_norm=extra, replay_gap=err)
        return carry, logs


def sources():
    return {k: sha(HERE / k) for k in ("delay29.py", "eligible29.py")}


def setup():
    spec = json.loads((HERE / "study.json").read_text())
    spec["label"] = "deferred"
    spec["spec"]["confidence_traces"] = sources()
    spec["arms"] = {"joint": {}}
    return spec


def run(file):
    plan = json.loads((HERE / file).read_text())
    assert plan == setup()
    declared = json.loads((HERE / "credit_probe.json").read_text())
    assert declared["pass_filter"] and declared["median"] >= 0.1 and declared["count"] == 1008
    assert all(sha(HERE / name) == digest for name, digest in declared["sources"].items())
    proof = json.loads((HERE / "delayed_exact_cuda.json").read_text())
    assert proof["sources"] == sources() and proof["verified"]
    with patch.object(C, "Engine", Engine):
        T.run(T.Arm("joint", **plan["base"]), plan["spec"], plan["label"], keep=plan["keep"])


if __name__ == "__main__":
    if sys.argv[1] == "config":
        save("deferred", setup())
    else:
        run(sys.argv[1])
