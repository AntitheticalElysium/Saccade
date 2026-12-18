"""Structural check, not a trained reader. One untrained head with an empty answer on real AP1 tokens."""

import json
import torch
import numpy as np
from torch import nn
from features import init, OUT, ROOT, DATA


class Hook(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(512, 32)
        self.k = nn.Linear(256, 32)
        self.v = nn.Linear(256 * 3, 256)
        self.g = nn.Parameter(torch.zeros(()))

    def forward(self, h, x, archive, stamp, when, active):
        query = self.q(torch.cat([h[:, ::2], x[:, ::2]], -1))
        keys = self.k(archive[:, :256])
        values = self.v(archive)
        scores = query @ keys.T / (32**0.5)
        ok = stamp[None, :] <= when[:, None] - 5
        scores = scores.float().masked_fill(~ok[None], -torch.inf)
        probs = torch.cat([scores, scores.new_zeros(1, len(when), 1)], -1).softmax(-1)[:, :, :-1]
        answer = probs.to(values.dtype) @ values
        residual = (active[:, None] * self.g.tanh() * answer).to(h.dtype)
        return torch.stack((h[:, ::2] + residual, h[:, 1::2]), 2).flatten(1, 2)


def forward(net, x, carry, seq, hook, archive, stamp, when, active):
    y = x
    states = []
    for i, (norm, mix, c) in enumerate(zip(net.norms, net.mixers, carry)):
        if i == 3:
            y = hook(y, x, archive, stamp, when, active)
        z, c = mix(norm(y), c, seq)
        states.append(c)
        y = y + z
    return net.final_norm(y), tuple(states)


def err(a, b):
    a, b = a.float(), b.float()
    return {
        "max": float((a - b).abs().max()),
        "rms": float((a - b).square().mean().sqrt()),
        "rel": float((a - b).norm() / b.norm().clamp(min=0.000001)),
    }


def states(a, b):
    return {
        f: err(torch.stack([getattr(v, f) for v in a]), torch.stack([getattr(v, f) for v in b]))
        for f in ("angle", "ssm", "k", "v")
    }


def main():
    torch.manual_seed(6152)
    m = init()
    h = m.belief
    z = dict(np.load(DATA / "meta0.npz"))
    first = np.where(z["first"][0])[0][1]
    prefix = first - 48
    end = first + 16

    def to(a):
        return torch.as_tensor(a, device="cuda")

    features = to(np.load(OUT / "features0.npy", mmap_mode="r")[0, :end].copy())
    sensor = features[:, 0]
    embedding = features[:, 1]
    t = torch.arange(prefix, end, device="cuda")
    reset = to(z["first"][0, prefix:end])
    assert int(reset.sum()) == 1
    seq = reset.long().cumsum(0)[None].repeat_interleave(2, dim=1)
    before = torch.arange(end - 1, device="cuda")
    before = before[~to(z["first"][0, 1:end])]
    stamp = before + 1
    hook = Hook().cuda().eval()
    initial = h.initial(1, "cuda")
    active = torch.ones(len(t), device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        tokens = h.tokens(
            embedding[None], to(z["reward"][:1, :end]), to(z["done"][:1, :end]), to(z["act"][:1, :end]).long()
        )
        x = tokens[:, prefix * 2 :]
        # Action and following percept with the incoming outcome, separate from the old sensory observation.
        archive = torch.cat([sensor[before], tokens[0, 2 * before + 1], tokens[0, 2 * stamp]], -1)

        def full(rows=archive, mask=active, x0=x):
            return forward(h, x0, initial, seq, hook, rows, stamp, t, mask)

        def chunks(size, reader=True, mask=active):
            carry = initial
            parts = []
            for i in range(0, len(t), size):
                j = i + size
                step = reset[i:j].long().cumsum(0)[None].repeat_interleave(2, dim=1)
                xx = x[:, 2 * i : 2 * j]
                if reader:
                    # Finish only transitions that have actually happened in this shorter prefix.
                    eligible = stamp <= t[i:j][-1]
                    y, carry = forward(
                        h, xx, carry, step, hook, archive[eligible], stamp[eligible], t[i:j], mask[i:j]
                    )
                else:
                    y, carry = h(xx, carry, step)
                parts.append(y)
            return torch.cat(parts, 1), carry

        with torch.no_grad():
            native, c0 = h(x, initial, seq)
            zero, c1 = full()
            report = dict(zero=err(zero, native), zero_carry=states(c1, c0))
            assert torch.equal(native, zero) and all(a["max"] == 0 for a in report["zero_carry"].values())
            hook.g.fill_(0.35)
            y, c2 = full()
            report["open"] = err(y, native)
            assert report["open"]["rms"] > 0.00001
            for size in (16, 1):
                for key, has, ref, state in [("native", False, native, c0), ("read", True, y, c2)]:
                    a, c = chunks(size, has)
                    report[key + str(size)] = dict(output=err(a, ref), carry=states(c, state))
            focus = 12
            same = stamp <= t[focus] - 5
            changed = archive.clone()
            changed[~same] = torch.randn_like(changed[~same]) * 3
            future, _ = full(rows=changed)
            split = (focus + 1) * 2
            report["too_new"] = err(future[:, :split], y[:, :split])
            report["later_eligible"] = err(future[:, split:], y[:, split:])
            assert report["too_new"]["max"] == 0 and report["later_eligible"]["max"] > 0
            x1 = x.clone()
            x1[:, split - 1 :] = torch.randn_like(x1[:, split - 1 :]) * 3
            other, _ = full(x0=x1)
            report["future_action"] = err(other[:, : split - 1], y[:, : split - 1])
            assert report["future_action"]["max"] == 0
            use = torch.zeros_like(active)
            use[focus] = 1
            # Does an answer alter a later request if all later observations, actions and beliefs
            # used to build the independent archive are held fixed? Use the streaming path too.
            captures = []
            recorder = hook.q.register_forward_hook(
                lambda module, args, out: captures.append(out.detach().clone())
            )
            base_stream, _ = chunks(1, True, torch.zeros_like(active))
            q0 = torch.cat(captures, 1)
            captures.clear()
            pulse_stream, _ = chunks(1, True, use)
            q1 = torch.cat(captures, 1)
            recorder.remove()
            report["future_query_change"] = err(q1[:, focus + 1 :], q0[:, focus + 1 :])
            report["stream_after_pulse"] = err(pulse_stream[:, split:96], base_stream[:, split:96])
            assert torch.equal(q0, q1) and report["stream_after_pulse"]["rms"] > 0
            pulse, st = full(mask=use)
            report["pulse"] = {
                i: err(pulse[:, 2 * i : 2 * i + 2], native[:, 2 * i : 2 * i + 2])["rms"]
                for i in (0, 11, 12, 13, 20, 28, 44, 47, 48, 49, 63)
            }
            report["after_reset"] = err(pulse[:, 96:], native[:, 96:])
            report["pulse_carry_final"] = states(st, c0)
            assert report["after_reset"]["max"] == 0
            assert report["pulse"][11] == 0 and report["pulse"][13] > 0
        # Only the hook requires gradients. An arbitrary future scalar tests existence of a credit path.
        hook.zero_grad(set_to_none=True)
        answer, _ = full(mask=use)
        obj = (answer[:, 2 * (focus + 8) + 1].float() * torch.linspace(-1, 1, 256, device="cuda")).mean()
    obj.backward()
    report["grad"] = {k: float(p.grad.norm()) for k, p in hook.named_parameters()}
    assert all(torch.isfinite(p.grad).all() for p in hook.parameters())
    assert report["grad"]["q.weight"] > 0
    report["peak"] = round(torch.cuda.max_memory_allocated() / 2**20)
    hook.zero_grad(set_to_none=True)
    with torch.no_grad():
        hook.g.zero_()
    with torch.autocast("cuda", torch.bfloat16):
        answer, _ = full(mask=use)
        obj = (answer[:, 2 * (focus + 8) + 1].float() * torch.linspace(-1, 1, 256, device="cuda")).mean()
    obj.backward()
    report["initial_grad"] = {k: float(p.grad.norm()) for k, p in hook.named_parameters()}
    assert report["initial_grad"]["g"] > 0 and report["initial_grad"]["q.weight"] == 0
    print(json.dumps(report), flush=True)
    (ROOT / "scan.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
