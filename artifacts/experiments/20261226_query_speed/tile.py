"""Bound the motor's activations on 256-step chunks, keeping gradients across internal boundaries.

The two temporal layers let a score depend on at most eight previous
motor positions. Replay those, including the original set of sampled rows,
without charging their losses. Only real chunk boundaries detach the prior.
"""

import os
import torch
import torch.nn.functional as F
from base import MO
from variants import replacement


def motor_access(old):
    return replacement(
        old,
        [
            (
                "torch.rand(len(n), self.entries, device=dev, generator=draw)",
                "(draw if torch.is_tensor(draw) else torch.rand(len(n), self.entries, device=dev, generator=draw))",
            )
        ],
    )


def motor_info(old):
    return replacement(
        old,
        [
            (
                "last.norm(dim=-1)).mean()",
                "last.norm(dim=-1)).mean()\n        self.apart_by_step=((last - last.mean(2, keepdim=True)).norm(dim=-1) / last.norm(dim=-1)).mean(2)",
            )
        ],
    )


def onward(views, motor, store, seen, past, dice, step, none, total, params, got):
    b, n = seen.row.shape
    assert b == 1 and step >= motor.window
    # Changing draw shape changes the CUDA RNG. Generate in the native order.
    draw = torch.rand(n, motor.entries, device=seen.row.device, generator=dice)
    halo = sum(int(x.temporal) for x in motor.layers) * motor.window
    count = right = combined = apart = 0.0
    for t in range(0, n, step):
        lo, hi = max(t - halo, 0), min(n, t + step)
        piece = MO.Seen(**MO.each(seen.__dict__, lambda x: x[:, lo:hi]))
        preds, _, carry = motor(views, store, piece, past if lo == 0 else None, draw=draw[lo:hi])
        labels = seen.teach[:, t:hi]
        valid = labels < none
        y = preds[:, t - lo :]
        ce = F.cross_entropy(y.flatten(0, 1), labels.flatten().clamp(max=none - 1), reduction="none")
        size = valid.sum()
        loss = (ce * valid.flatten()).sum()
        combined = combined + loss.detach()
        count = count + size
        right = right + ((y.argmax(-1) == labels) & valid).sum()
        apart = apart + motor.apart_by_step[:, t - lo :].sum()
        for g, z in zip(got, torch.autograd.grad(loss / total, params, allow_unused=True), strict=True):
            if z is not None:
                g += z
        del preds, y, ce, loss
    return combined, right, count, apart / n, carry


def learn(self, a, store, rows):
    cfg, m = self.cfg, self.cfg["motor"]
    tuner = int(os.environ.get("QS_TILE", "64"))
    if a["c"]["teach"].shape[1] - cfg["data"]["context_prefix"] <= tuner:
        return original(self, a, store, rows)
    assert m["rows_at_once"] == 1
    n, micro = cfg["data"]["streams"], round(cfg["data"]["streams"] / len(rows))
    rows = rows[: max(1, round(len(rows) * m["watches"]))]
    if self.past is None:
        d, H = cfg["denoiser"], cfg["denoiser"]["heads"]

        def z():
            return torch.zeros(
                n, d["temporal_window"], H, 2 * m["tokens"], d["width"] // H, device=self.motor.start.device, dtype=torch.bfloat16
            )

        self.past = [(z(), z()) for b in self.motor.layers if b.temporal]
    P = cfg["data"]["context_prefix"]
    total = int((a["c"]["teach"][: len(rows), P:] < self.none).sum())
    got, mean = [torch.zeros_like(g) for g in self.grads], 0.0
    self.pulls["motor"].append(got[len(self.params) :])
    if not total:
        return
    with torch.autocast("cuda", torch.bfloat16):
        every = slice(0, len(rows))
        seen = MO.look_on(self.model, cfg, MO.each(a, lambda x: x[every]), store.lanes(every), self.dice)
        seen.teach = a["c"]["teach"][every, P:]
        for i, ri in enumerate(rows):
            at = slice(int(ri), int(ri) + 1)
            on = slice(i, i + 1)
            history = [tuple(z[at] for z in kv) for kv in self.past]
            res = onward(
                self.fields,
                self.motor,
                store.lanes(on),
                seen.streams(on),
                history,
                self.dice,
                tuner,
                self.none,
                total,
                self.params + self.views,
                got,
            )
            loss, right, num, apart, past = res
            mean = mean + loss / total
            for kv, new in zip(self.past, past):
                for z, q in zip(kv, new):
                    z[at] = q.to(z.dtype)
            self.log.append((float(loss), int(right), int(num), float(apart)))
    self.balance({"motor": mean})
    for g, new in zip(self.grads, got):
        new /= micro * self.balance.log_sigma.exp()[0]
        g += new


original = MO.Watcher.learn
