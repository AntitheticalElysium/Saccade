"""Pass the camera messages through the real acquisition graph.
Rollout choices, next beliefs and all location states are freshly computed.
The monitor and counterfactual teacher are outside this particular timing.
"""

import contextlib
import time
import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import exercise_time as ex
from runtime import M, TR, FAST, install, optimized, check
from saccade import gaze_rollout as GR, predictive_eye as PE, gaze_credit as GC
from place_ref import choice
from look_guard import loan
import session as S
from chronology import Publication
from before import prior
import instant
import quick_live
import replay

HOME = Path(__file__).resolve().parent
P = 8


class Capture:
    def __init__(self, net, fast):
        self.model = net
        self.sensor = net.sensor
        self.fast = fast
        self.keep = None
        self.static = None

    def init(self, c, obs, book, seed):
        self.c = c
        self.span = Publication(self.model, c, book["h"], obs, book["store"], seed)
        self.now = 0
        self.outputs = []
        self.chart = []

    def call(self, method):
        def sense(*args):
            p, v = method(*args)
            self.span.frag = p[:, P:]
            return p, v

        return sense

    def before(self):
        i = self.now % 64
        if not i:
            b = self.span.start()
            self.position = b.a[:, None].expand(-1, 4, -1).contiguous()
            self.covariance = b.h.covariance[:, None].expand(-1, 4, -1, -1).contiguous()
            self.cache = []
        b = self.span.blocks[-1]
        raw = (
            self.position,
            self.covariance,
            b.u[:, i : i + 1],
            b.first[:, i : i + 1],
            *(v[:, i : i + 1] for v in b.locale),
        )
        if self.static is None:
            self.static = tuple(v.contiguous().clone() for v in (*raw, *b.past))
        else:
            if not i:
                torch._foreach_copy_(self.static[7:], b.past)
            torch._foreach_copy_(self.static[:7], raw)

    def after(self):
        self.position, self.covariance, z, v = self.keep
        self.cache.append(
            (self.position[:, 3].clone(), self.covariance[:, 3].clone(), z[:, 0].clone(), v[:, 0].clone())
        )
        self.now += 1
        if self.now % 64:
            return
        b = self.span.blocks[-1]
        x, cov, z0, v0 = (torch.stack(q, 1) for q in zip(*self.cache))
        self.sensor.linearization = (z0, v0)
        x0 = torch.cat((b.a[:, None], x[:, :-1]), 1)
        P0 = torch.cat((b.h.covariance[:, None], cov[:, :-1]), 1)
        m, v = prior(self.sensor, x0, P0, b.u, b.first)
        b.recorded = [[(x, cov, m, v, None, None)]]
        self.span.complete(b)
        self.chart.append((b.post, b.p, b.before, b.sigma))

    def hear(self, _, args, y):
        k = args[-1]
        x, p, u, first, *tail = self.static
        visible, past = tuple(tail[:3]), tuple(tail[3:])
        net = self.sensor
        with torch.autocast("cuda", enabled=False):
            context = y[:, ::2].float()
            if k == 0:
                if self.fast:
                    self.flags = quick_live.flags(net)
                    start = quick_live.first_pose(self.flags, x, p, u, first)
                else:
                    start = prior(net, x[:, :1], p[:, :1], u, first)
                self.pick = [start]
            if self.fast:
                xx, pp, result = quick_live.step(
                    net, k, context, x, p, self.pick[-1], u, first, visible, past, self.flags
                )
                state = (xx, pp)
            else:
                net.anchor = x[:, k : k + 1]
                result, state, _ = instant.STEP(
                    net, k, context, x[:, k + 1], p[:, k + 1], u, first, self.pick[-1], visible, past, True
                )
            self.pick.append(state)
            if k == 2:
                self.keep = (
                    torch.cat([v[0] for v in self.pick], 1),
                    torch.cat([v[1] for v in self.pick], 1),
                    *net.linearization,
                )
            return torch.stack([context + result, y[:, 1::2].float()], 2).flatten(1, 2).to(y.dtype)

    @contextlib.contextmanager
    def active(self):
        acquire = GR.Rollout.step

        def step(roll, args, carry, base):
            self.before()
            y = acquire(roll, args, carry, base)
            self.after()
            return y

        hook = self.model.belief.recollection.register_forward_hook(self.hear)
        try:
            with (
                patch.object(GR.Rollout, "step", step),
                patch.object(self.model.perception, "periphery", self.call(self.model.perception.periphery)),
                patch.object(type(self.sensor), "compare", replay.contiguous_slices(16)),
            ):
                yield
        finally:
            hook.remove()


def build():
    n = 16
    net, cfg, opt, b, s = ex.build("cuda", n, cap=1265)
    with ex.context("cuda"), torch.no_grad():
        for j in range(3):
            ex.step(net, cfg, opt, b, s.next(64), j, update=False, chronology=True)
    assert b["store"].t == 200
    return net, cfg, b, s.next(256)


@torch.no_grad()
def test(net, cfg, book, c0, size, mode):
    torch.cuda.reset_peak_memory_stats()
    eye = PE.Controller(net, cfg, HOME / "run", torch.device("cuda"), 1)
    init = loan(4)
    eye.published.load_state_dict(init["candidate"])
    for k in ["mean", "std", "scale"]:
        getattr(eye, k).copy_(init[k])
    eye.mixture.fill_(0.8)
    chunk = {k: v[:, : P + size].copy() for k, v in c0.items()}
    clean, obs = S.instrument(chunk, torch.device("cuda"), noise=0.05)
    data = {k: torch.as_tensor(v, device="cuda") for k, v in clean.items()}
    # The current-frame eye never needs a rendered depth. The moment ledger
    # asks only for motion. Keep a blank slot where the renderer had geometry.
    data["position"] = torch.zeros((16, P + size, M.SP.SIZE), device="cuda")
    data["position"][..., -3:] = data["felt"][..., :3]
    uniform = torch.rand(
        16, size, device="cuda", dtype=torch.float64, generator=torch.Generator(device="cuda").manual_seed(91)
    )
    seen = Capture(net, mode == "fused")

    def acquire():
        past = net.belief.recollection.past(book["store"], 1265)
        trace = GC.Credit(clean, np.empty((0, 2), int), 92, torch.device("cuda"))
        if mode != "base":
            seen.init(clean, obs, book, 386)
        record = eye.rollout(
            data,
            P,
            (*book["carry"][:-1], past),
            book["cache"],
            book["record"],
            uniform,
            cfg["shortcut"]["context_signal"],
            93,
            trace,
        )
        if mode == "base":
            return record
        assert seen.now == size
        return (*record, *(torch.cat(v, 1) for v in zip(*seen.chart)))

    with (
        install(FAST),
        optimized(ex.GROUP),
        choice("fast"),
        seen.active() if mode != "base" else contextlib.nullcontext(),
    ):
        first = acquire()
        torch.cuda.synchronize()
        times = []
        for _ in range(4):
            start = time.monotonic()
            now = acquire()
            torch.cuda.synchronize()
            times.append(time.monotonic() - start)
        assert all(torch.equal(a, b) for a, b in zip(first, now))
    return dict(times=times, median=np.median(times), peak=torch.cuda.max_memory_allocated() / 2**30), [
        v.detach().float().cpu() for v in first
    ]


def run(name):
    check()
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.868)
    net, cfg, book, chunk = build()
    results = {}
    for n in [64, 256]:
        row = results[n] = {}
        for mode in ["base", "literal", "fused"]:
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            cost, arr = test(net, cfg, book, chunk, n, mode)
            row[mode] = cost
            if mode == "literal":
                ref = arr
            if mode == "fused":
                cost["changed"] = int((arr[0] != ref[0]).sum())
                cost["gap"] = [instant.diff(u, v) for u, v in zip(arr[1:], ref[1:])]
            print(mode, n, cost, flush=True)
            (HOME / (name + ".json")).write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
