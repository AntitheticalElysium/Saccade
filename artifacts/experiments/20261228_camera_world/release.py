"""Price the unchanged reciprocal release on estimated-range RGB observations.
As in the staged release, neither agent can access any old store. Retain the
location pathway's response to empty evidence as well as the moment pathway's.
"""

import sys
import time
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
import json
import local
import bundle
import walk3
import readings
from runtime import M, TR, D, variants, check, FAST, install
from saccade import predictive_eye as PE
from look_guard import loan

HERE = Path(__file__).parent.resolve()


def nothing(self, k, x, P, visible, mem):
    return (
        x.new_zeros(*x.shape[:-1], 2, 3),
        P.new_zeros(*P.shape[:-2], 2, 3, 3),
        x.new_zeros(*x.shape[:-1], 2, 11),
    )


class Empty:
    def __init__(self, net, warm):
        self.net = net.sensor
        self.warm = warm
        self.inputs = None

    def record(self, d):
        # Replace the supplied geometry before the first model operation.
        d["frames"] = d["frames"][..., :3].contiguous()
        step = d["felt"][..., :3].float().clone()
        step[:, 0] = 0.0
        self.u = step
        self.first = d["first"].contiguous()
        self.first[:, 0] = True
        n, t, _ = step.shape
        x, p = local.root(n, step.device)
        self.initial = (x, p)
        self.motion = local.count(x, step, self.first)
        prev = torch.cat((x[:, None], self.motion[:, :-1]), 1)
        self.A = walk3.coefficients(step, prev)[0]
        q, r = self.net.noise(step)
        self.growth = torch.stack((q, q, r), -1)
        s = bundle.pack(d["frames"]) / 255.0
        depths = self.net.dnn(s.flatten(0, 1))[:, 1::3, 1::3].reshape(n, t, 81)
        d["position"] = local.O.pack(self.motion, depths, step)
        self.phase = "warm"
        return d

    def stage(self, trace, t):
        prior = self.warmed if t == self.warm else self.latest
        pack = (self.A[:, t : t + 1], self.growth[:, t : t + 1], self.u[:, t : t + 1], prior)
        if t == trace.last:
            self.probe = tuple(v.clone() for v in pack)
        if self.inputs is None:
            self.inputs = tuple(v.contiguous().clone() for v in pack)
            self.latest = torch.empty_like(prior)
        else:
            torch._foreach_copy_(self.inputs, pack)
        self.phase = "look"

    def advance(self, y, k):
        net = self.net
        a, q, u, before = self.inputs if self.phase == "look" else self.probe
        if k == 0:
            self.pred = a @ before @ a.mT + torch.diag_embed(q)
            self.next = [self.pred[:, :1]]
        p = self.next[-1]
        sizes = (
            torch.stack([0.5 * (p[..., 0, 0] + p[..., 1, 1]), p[..., 2, 2]], -1).clamp(min=1.0e-12).log()
            * 0.25
        )
        z = torch.cat([y.new_zeros(len(y), 1, 22), u, sizes], -1)
        hearing = net.listen[k](z)
        ans = net.trust[k](F.layer_norm(y + hearing, (256,)))
        extra = F.softplus(ans[..., 2:] - 5.0).square() * net.units
        post = self.pred[:, k + 1 : k + 2] + torch.diag_embed(torch.cat([extra[..., :1], extra], -1))
        self.next.append(post)
        diag = post.diagonal(dim1=-2, dim2=-1).clamp(min=1.0e-10).log() * 0.25
        if k == 2 and self.phase == "look":
            self.latest.copy_(torch.cat(self.next, 1))
        return hearing + net.message[k](torch.cat([torch.zeros_like(diag), diag], -1))

    def hear(self, m, args, y):
        k = args[-1]
        with torch.autocast("cuda", enabled=False):
            h = y[:, ::2].float()
            if self.phase == "warm":
                assert h.shape[1] == self.warm
                u = self.u[:, : self.warm]
                first = self.first[:, : self.warm]
                if k == 0:
                    self.prior = self.net.zero_proof(*self.initial, u, first, True)
                    self.all = [self.prior[1][:, -1:]]
                delta, self.prior, _ = self.net.update(
                    k, h, *self.initial, u, first, self.prior, None, None, True
                )
                self.all.append(self.prior[1][:, -1:])
                if k == 2:
                    self.warmed = torch.cat(self.all, 1)
            else:
                assert h.shape[1] == 1
                delta = self.advance(h, k)
            return torch.stack([h + delta, y[:, 1::2].float()], 2).flatten(1, 2).to(y.dtype)


@torch.no_grad()
def inspect_gate(name, limit=0):
    check()
    torch.cuda.set_per_process_memory_fraction(0.866)
    TR.pin_kernels()
    trained = torch.load(HERE / "run" / "pilot.pt", weights_only=False, map_location="cpu", mmap=True)
    cfg = trained["cfg"]
    net = M.M0(cfg)
    net.sensor = local.Camera()
    net.load_state_dict(trained["model"])
    net.cuda().eval()
    net.denoiser.place.fields.watching = False
    episodes = D.load_split(cfg)["monitor"]
    if limit:
        episodes = episodes[: int(limit)]
    dev = torch.device("cuda")
    state = Empty(net, cfg["fixation"]["predictive_eye"]["release"]["warm"])
    base = PE.Trace.before

    def start(trace, t, carry, pred):
        state.stage(trace, t)
        return base(trace, t, carry, pred)

    qualify = variants.replacement(
        PE.qualify,
        [
            ('                d["first"][:,0]=True', "                d=state.record(d)"),
            (
                "                    choice,b_=choice[:,:-1]",
                '                    state.phase="judge"\n                    choice,b_=choice[:,:-1]',
            ),
        ],
        state=state,
    )
    with tempfile.TemporaryDirectory(dir=HERE / "run") as tmp:
        eye = PE.Controller(net, cfg, Path(tmp), dev, 1)
        init, old = loan(4), loan(3)
        eye.load_state(
            dict(
                init,
                published=old["candidate"],
                served_version=old["version"],
                optimizer=eye.opt.state_dict(),
                anchor=None,
                buffer=None,
                trace_rows=0,
                log_bytes=0,
            )
        )
        report = []
        with (
            install(FAST),
            patch.object(PE, "qualify", qualify),
            patch.object(PE.Trace, "before", start),
            patch.object(local.Camera, "compare", nothing),
            readings.evaluation("base", "reuse"),
        ):
            hook = net.belief.recollection.register_forward_hook(state.hear)
            try:
                then = time.monotonic()
                result = PE.qualify(net, eye, episodes)
                torch.cuda.synchronize()
                report = dict(
                    seconds=time.monotonic() - then,
                    result=result,
                    episodes=len(episodes),
                    peak=torch.cuda.max_memory_allocated() / 2**30,
                )
                print(len(episodes), report["seconds"], report["peak"])
            finally:
                hook.remove()
        (HERE / (name + ".json")).write_text(
            json.dumps(report, indent=1, allow_nan=False, default=lambda v: v.item()) + "\n"
        )


if __name__ == "__main__":
    inspect_gate(*sys.argv[1:])
