"""Extra derivative for risk, no change to the forward. Cache only the local factorization for a scalar emission."""

import sys, math, json, copy, time, gc
from pathlib import Path
from unittest.mock import patch
from base29 import HERE, RUN, torch, np, sha, save, GPU
import core29 as C
import belief29 as B
from torch.nn import functional as F


def named(head):
    return [("body.0", head.body[0]), ("hint", head.hint), ("mass.0", head.mass[0]), ("mass.2", head.mass[2])]


def compute(head, observed, hidden):
    h = F.layer_norm(hidden, (256,))
    if head.mode == "local":
        h = torch.zeros_like(h)
    assert head.mode in ("active", "local")
    z = ((observed - head.body_norm[0]) / head.body_norm[1]).clamp(-6, 6)
    b, u = head.body[0](z), head.hint(h)
    y = torch.cat([F.silu(b), u], -1)
    a = head.mass[0](y)
    v = F.silu(a)
    prediction = head.mass[2](v)
    return torch.exp(-7 + 7 * torch.tanh(prediction.squeeze(-1) / 7)), (z, h, y, v), (b, u, a, prediction)


def trace(head, body, hidden, reference):
    # No path to an earlier belief. Compute local derivatives before the optimizer changes.
    with torch.enable_grad(), torch.autocast(hidden.device.type, enabled=False):
        r, ins, outs = compute(
            head, body.detach().to(head.hint.weight.dtype), hidden.detach().to(head.hint.weight.dtype)
        )
        slopes = torch.autograd.grad(r.sum(), outs)
    return [(x.detach(), d.detach()) for x, d in zip(ins, slopes)], (
        r.detach() - reference.detach()
    ).abs().max()


def credit(head, parts, pathgrad):
    result = {}
    # Each earlier increment i contributes to every prefix ending on or after i.
    amount = pathgrad.flip(1).cumsum(1).flip(1)
    for idx, (name, proj) in enumerate(named(head)):
        x = torch.cat([p[idx][0] for p in parts], dim=1)
        u = torch.cat([p[idx][1] for p in parts], dim=1)
        assert x.shape[:2] == u.shape[:2] == amount.shape
        gradient = (u * amount[..., None]).flatten(0, 1)
        result[name + ".weight"] = gradient.T @ x.flatten(0, 1)
        if proj.bias is not None:
            result[name + ".bias"] = gradient.sum(0)
    return result


def add(head, parts, gradient):
    with torch.no_grad():
        delta = credit(head, parts, gradient)
        params = dict(head.named_parameters())
        for k, v in delta.items():
            assert params[k].grad is not None
            params[k].grad.add_(v)
        return torch.linalg.vector_norm(torch.stack([z.norm() for z in delta.values()]))


def flags(head):
    return {w for w in head.state_dict() if w.startswith(("mass.", "body.", "hint."))}


def proof():
    torch.manual_seed(8216)
    spec = dict(body=[([0.0] * 30), ([1.0] * 30)], pairs=[([0.0] * 89), ([1.0] * 89)])
    results = []
    for changed in (False, True):
        for dtype in (torch.float32, torch.float64):
            h = C.frame29.Estimate("active", 1.0, spec).to(dtype)
            torch.nn.init.normal_(h.mass[-1].weight, std=0.2)
            block = [11, 23, 17, 31, 18]
            refs = []
            tapes = []
            offsets = []

            for i, n in enumerate(block):
                if changed:
                    with torch.no_grad():
                        for p in h.parameters():
                            p.add_(torch.randn_like(p) * 0.007)
                x = torch.randn(2, n, 30, dtype=dtype)
                state = torch.randn(2, n, 256, dtype=dtype)
                ref = copy.deepcopy(h)
                refs.append(dict(ref.named_parameters()))
                val = compute(ref, x, state)[0]
                offsets.append(val)
                factors, err = trace(h, x, state, val)
                tapes.append(factors)
                assert float(err) == 0.0
            signal = torch.cat(offsets, 1)
            fresh = sum(block[:-1])
            start = signal[:, :fresh].cumsum(1)
            last = start[:, -1:] + signal[:, fresh:].cumsum(1)

            # New intervals with endpoints on either side of the past/current boundary.
            ids = torch.arange(0, fresh, 4)
            delta = last[:, :, None] - start[:, None, ids]
            loss = (delta.log() * torch.sin(75 * delta)).sum() + (start[:, -1] * 0.004).sum()
            grad = torch.autograd.grad(loss, start, retain_graph=True)[0]
            loss.backward(retain_graph=True)
            seen = credit(h, tapes[:-1], grad)
            assert set(seen) == flags(h)

            def flat(g):
                return torch.cat([v.flatten() for _, v in sorted(g.items())])

            target = {k: sum(params[k].grad for params in refs[:-1]) for k in seen}
            final = {k: refs[-1][k].grad for k in seen}
            truth = flat(target) + flat(final)
            error = float((flat(seen) + flat(final) - truth).norm() / truth.norm())
            missing = float((flat(final) - truth).norm() / truth.norm())
            pulse = torch.zeros_like(start)
            pulse[0, 37] = 1.0
            pulse[0, 15] = -1.0
            actual = credit(h, tapes[:-1], pulse)

            raw = torch.cat(offsets[:-1], 1)[0, 16:38].sum()
            called = [(j, k) for j, r in enumerate(refs[:-1]) for k in sorted(seen)]
            q = torch.autograd.grad(raw, [refs[j][k] for j, k in called], allow_unused=True)
            total = {
                k: sum(dx for (i, key), dx in zip(called, q) if key == k and dx is not None) for k in seen
            }
            pulse_error = float((flat(actual) - flat(total)).norm() / flat(total).norm())
            assert max(error, pulse_error) < (5e-6 if dtype == torch.float32 else 1e-12)
            results.append(
                dict(changed=changed, dtype=str(dtype), relative=error, missed=missing, pulse=pulse_error)
            )
    print(results)
    save("eligibility_math", results)


if __name__ == "__main__":
    proof()
