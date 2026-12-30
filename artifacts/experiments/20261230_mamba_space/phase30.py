"""A timing experiment in the actual six neural layers. One carry, three input rows, two possible read dates.
No extra recurrent coefficients. The published API stays outside this experiment."""

from base30 import (
    C,
    D,
    E,
    TR,
    R,
    F,
    M,
    T,
    B,
    torch,
    np,
    save,
    check,
    sha,
    replacement,
    HERE,
    RUN,
    OLD,
    GPU,
)
import develop30 as A
import assess30 as S
import interface30 as I
import recurrence29 as V
import curve29 as Q
import sys, json, math, gc, contextvars, contextlib
from pathlib import Path
from unittest.mock import patch

LABEL = "phases"
EARLIER = "measurement"
LATER = "percept"
PROMPT = contextvars.ContextVar("phase", default=None)
NORMAL = C.Route.use


def adapter(arm):
    assert arm.interface == "serial" and arm.mode == "direct"
    assert arm.name in (EARLIER, LATER)
    head = F.Estimate("direct", arm.power)
    torch.nn.init.kaiming_uniform_(head.listen.weight, a=math.sqrt(5))
    return head


def phases(net, paired, feature, carry, seq_idx=None, backend=None, fresh=None):
    # This is the entire architectural change. One evolving state runs through the
    # measurement, ordinary percept, and action in each observation cycle.
    n = paired.shape[1] // 2
    assert feature.shape[1] == n and paired.shape[1] == 2 * n
    x = torch.stack((feature.to(paired.dtype), paired[:, ::2], paired[:, 1::2]), 2)
    if seq_idx is not None:
        seq = seq_idx[:, ::2].repeat_interleave(3, 1)
        if fresh is None:
            life = seq_idx[:, ::2]
            fresh = life != torch.nn.functional.pad(life[:, :-1], (1, 0))
    else:
        seq = None
    states = []
    for i, (norm, mix, h) in enumerate(zip(net.norms, net.mixers, carry)):
        if i in net.recollection.layers:
            # As before, only the percept asks in these rounds. Time of a query is the frame number.
            p = net.recollection(
                x[:, :, 1:].flatten(1, 2),
                carry[-1],
                fresh,
                net.recollection.layers.index(i),
            )
            x = torch.stack((x[:, :, 0], p[:, ::2], p[:, 1::2]), 2)
        y, c = mix(norm(x.flatten(1, 2)), h, seq, backend)
        x = x + y.unflatten(1, (n, 3))
        states.append(c)
    z = net.final_norm(x.flatten(1, 2)).unflatten(1, (n, 3))
    return z[:, :, 1:].flatten(1, 2), (*states, carry[-1].after(n, fresh)), z[:, :, 0]


@contextlib.contextmanager
def use(bridge):
    if bridge.arm.interface != "serial":
        with NORMAL(bridge):
            yield bridge
        return
    net = bridge.model.belief
    chosen = bridge.arm.name == EARLIER
    signal = bridge.sense[-1]
    if bridge.intervention == "noinput":
        signal = torch.zeros_like(signal)
    state = bridge.state
    token = PROMPT.set(bridge)

    def forward(x, carry, seq_idx=None, backend=None, fresh=None):
        y, h, z = phases(net, x, signal, carry, seq_idx, backend, fresh)
        bridge.expression = z if chosen else y[:, ::2]
        return y, h

    def hear(_, params, y):
        return y

    def register(m, args, pair):
        old = bridge.test_hidden
        if old is None:
            bridge.test_hidden = bridge.expression
        try:
            state(m, args, pair)
        finally:
            bridge.test_hidden = old
        bridge.heard = bridge.expression

    try:
        with (
            patch.object(bridge, "state", register),
            patch.object(bridge, "hear", hear),
            patch.object(net, "forward", forward),
            NORMAL(bridge),
        ):
            yield bridge
    finally:
        PROMPT.reset(token)


# The regular return to the world and filing in the store are never changed. Retain the
# geometric read age in the diagnostic copy for every intervention and for original replay.
versions = replacement(
    V.versions,
    [
        (
            'out["post_" + label] = z[:, ::2].detach()',
            'out["post_" + label] = PROMPT.get().heard.detach()',
        )
    ],
    PROMPT=PROMPT,
)
SLOT = [("posterior=post,", "posterior=st.heard,")]
visible = replacement(R.make_visible, SLOT)
observe = replacement(
    R.make_visible,
    SLOT
    + [
        (
            "read = model.denoiser.place.run(mem, z, c, P, post, paid)",
            "model.denoiser.place.run(mem, z, c, P, post, paid, reads=False)",
        ),
        (
            "slices = take(model, c, mem, percept.parts(), memory, mem, read, code, noise)",
            "slices = None",
        ),
    ],
)


@contextlib.contextmanager
def active():
    with (
        patch.object(I, "build", adapter),
        patch.object(C.Route, "use", use),
        patch.object(V, "versions", versions),
        patch.object(R, "make_visible", visible),
        patch.object(Q, "observe", observe),
    ):
        yield


def valid(plan="phases.json"):
    x = json.loads((HERE / plan).read_text())
    assert x["spec"]["phases"] == sha(__file__)
    return x


if __name__ == "__main__":
    valid()
    with active():
        name = sys.argv[2]
        if sys.argv[1] == "fit":
            gate = json.loads((HERE / "phase_gpu.json").read_text())
            assert gate["code"] == sha(__file__) and gate["config"] == sha(
                HERE / "phases.json"
            )
            e, h = A.train("phases.json", name)
            save(
                "phase_train_" + name,
                dict(source=sha(__file__), groups=len(h), identity=A.identity(e)),
            )
        elif sys.argv[1] == "read":
            S.run("phases.json", name)
        elif sys.argv[1] == "history":
            S.history("phases.json", name)
        elif sys.argv[1] == "pair":
            import oldpair30 as O

            O.trial("phases", name)
        elif sys.argv[1] == "switch":
            import repair30

            for first in (False, True):
                repair30.run("phases", name, first)
        elif sys.argv[1] == "cues":
            import later_world30 as U

            U.run("phases", name, U.PANELS)
        elif sys.argv[1] == "pulse":
            import propagate30 as W

            for m in ("good", "poor"):
                W.process("phases", name, m)
        elif sys.argv[1] == "input":
            import input30

            with torch.no_grad():
                input30.trial(LABEL + "-" + name)
        else:
            raise ValueError()
