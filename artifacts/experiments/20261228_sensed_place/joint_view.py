"""Predict motion before the view, refine it after. Both learn from observing. No expert."""

import sys
import json
import time
import torch

import data_view as D
from fit import dataset
from view_model import Local, objective, Step


class Pair(Local):
    def __init__(self, kind):
        super().__init__("both")
        self.kind = kind
        if kind == "residual":
            self.prior_step = Step("action")
        assert kind in ("masked", "residual")

    def prior(self, commands):
        if self.kind == "residual":
            return self.prior_step(actions=commands)
        # Exactly the same model with the image comparison switched off.
        onehot = ((commands[..., None] == torch.arange(6, device=commands.device)).float() * 2).flatten(1)
        act = torch.nn.functional.pad(onehot, (153, 0))
        val = self.step.out(act)
        return val * val.new_tensor([0.5, 0.25, 0.4])

    def after(self, left, right, commands, prior):
        corr = self.step(left, right, commands)
        return corr + prior if self.kind == "residual" else corr

    def pair(self, prev, current, cmd=None, obs=None):
        return self.after(prev, current, cmd, self.prior(cmd))

    def blind(self, prev, current):
        # No executed commands at all. Deliberate input masking in training for this case.
        assert self.kind == "masked"
        dummy = torch.full((len(prev), 8), -1, device=prev.device)
        return self.step(prev, current, dummy)

    def loss(self, x, d, act, idx):
        if self.kind == "masked":
            groups = (torch.arange(len(act), device=x.device) + idx) % 4
            mask = torch.stack([groups != 0, groups != 1], -1)
            u = self.step(x[:, 0], x[:, 1], act, mask=mask)
            return objective(x, d, u)[0]
        prior = self.prior(act)
        after = self.after(x[:, 0], x[:, 1], act, prior)
        return 0.5 * (objective(x, d, prior)[0] + objective(x, d, after)[0])


def Restore(state):
    m = Pair(state["meta"]["variant"])
    m.load_state_dict(state["state"])
    return m


def train(kind, steps=2400, seed=2401):
    name = f"{kind}_{seed}_{steps}"
    dst = D.OUT / f"{name}.pt"
    if dst.exists():
        raise RuntimeError("already fitted")
    torch.manual_seed(seed)
    m = Pair(kind)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.001)
    gen = torch.Generator().manual_seed(seed * 1009 + 19)
    state = dataset("both", "cpu")
    x = state["rgb"]
    trace = []
    t0 = time.monotonic()
    for idx in range(1, steps + 1):
        lane = torch.randint(len(x), (48,), generator=gen)
        t = torch.randint(x.shape[1] - 1, (48,), generator=gen)
        frames = torch.stack([x[lane, t], x[lane, t + 1]], 1).float() / 255
        cmd = state["command"][lane, t]
        opt.zero_grad(set_to_none=True)
        d = m.distance(frames.flatten(0, 1))
        cost = m.loss(frames, d, cmd, idx)
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.002 * min(1.0, (idx + 32) / 100.0, 0.2 + 2 * (1.0 - idx / steps))
        opt.step()
        if idx <= 2 or idx % 200 == 0 or idx == steps:
            r = [idx, time.monotonic() - t0, cost.item(), norm.item(), d.detach().mean().item()]
            print(name, *[round(a, 4) for a in r], flush=True)
            trace.append(r)
    meta = dict(
        variant=kind,
        args=dict(mode="both", seed=seed, n=steps),
        streams=list(state),
        history=trace,
        count=sum(p.numel() for p in m.parameters()),
        elapsed=time.monotonic() - t0,
    )
    torch.save(dict(meta=meta, state=m.state_dict()), dst.with_suffix(".partial"))
    dst.with_suffix(".partial").replace(dst)
    (D.HOME / f"{name}.json").write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    train(sys.argv[1])
