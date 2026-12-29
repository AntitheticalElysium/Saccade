"""Does the ordinary 64-step truncation miss appreciable confidence credit? TRAIN 20 only."""

import json
import sys
import time
from base29 import TR, HERE, torch, np, save, sha, GPU
import core29 as C
import belief29 as B
import curve29
import evaluate29 as E
import eligible29 as O
from sharing29 import check


def issued(parts):
    p = torch.zeros_like(parts[0][:, :0])
    for x in parts:
        p = x.cumsum(1) if not p.shape[1] else torch.cat([p, p[:, -1:] + x.cumsum(1)], 1)
    return p


def flat(values):
    return torch.cat([v.flatten() for v in values])


def exact(head, data, hist, check_direct):
    # A walk, one sample, no averaging gradients over worlds with opposite effects.
    assert hist["field"].shape == (1, 960, 2, 24)
    params = {k: v for k, v in head.named_parameters() if k in O.flags(head)}
    assert len(params) == 7
    previous = []
    snapshots = []
    measured = []
    checkgap = []
    issuedgap = []
    for t in range(0, 960, 64):
        end = t + 64
        body = data[1]["body"][:, t:end].float()
        hidden = hist["posterior"][:, t:end].float()
        cost = O.compute(head, body, hidden)[0]
        trace, gap = O.trace(head, body, hidden, hist["noise"][:, t:end])
        issuedgap.append(gap)
        # No derivative through the estimated translations, or to previous neural states.
        h = torch.cat([hist["field"][:, t:end], hist["estimate"][:, end - 1 : end]], 1)

        def score(path):
            u = B.Update(h, path, 0, None, None, cost)
            return B.movement(u, data[1]["pose"][:, :end], data[-1][:, :end])[0]

        if t:
            past = issued(previous).detach().requires_grad_()
            whole = torch.cat([past, past[:, -1:] + cost.cumsum(1)], 1)
            grad = torch.autograd.grad(score(whole), [*params.values(), past])
            near = flat(grad[:-1])
            extra = O.credit(head, snapshots, grad[-1])
            more = flat(extra[k] for k in params)
            total = near + more
            rel = more.norm() / total.norm().clamp_min(1.0e-10)
            cos = torch.nn.functional.cosine_similarity(total, near, 0)
            measured.append(torch.stack([rel, cos, near.norm(), more.norm(), total.norm()]))
            if check_direct and end in (128, 512, 960):
                all_inc = [
                    O.compute(
                        head,
                        data[1]["body"][:, a : a + 64].float(),
                        hist["posterior"][:, a : a + 64].float(),
                    )[0]
                    for a in range(0, end, 64)
                ]
                direct = issued(all_inc)
                assert torch.equal(whole.detach(), direct.detach())
                target = flat(torch.autograd.grad(score(direct), list(params.values())))
                checkgap.append((target - total).norm() / target.norm().clamp_min(1.0e-10))
        previous.append(cost.detach())
        snapshots.append(trace)
    return (
        torch.stack(measured).cpu().numpy(),
        float(max(checkgap, default=0)),
        float(torch.stack(issuedgap).max()),
    )


def run():
    assert GPU
    TR.pin_kernels()
    model, head, arm, ck = E.opened("study.json", "joint")
    head.requires_grad_(True)
    tic = time.monotonic()
    info = dict(
        model=ck,
        sources={s: sha(HERE / s) for s in ("credit_probe.py", "curve29.py", "eligible29.py")},
        fields=["missing/whole", "cosine", "truncated", "extra", "full"],
        source=E.source(),
    )
    tables = []
    for mode in ("clean", "good", "poor"):
        errors = []
        forward = []
        values = []
        for j in range(0, 24, 2):
            check()
            data = C.block([(20, k, mode, 28439) for k in (j, j + 1)], total=960)
            hist = curve29.without_drawing(model, head, arm, data)
            for i in (0, 1):
                inputs = (None, {k: v[i : i + 1] for k, v in data[1].items()}, data[2][i : i + 1])
                q, e, f = exact(head, inputs, {k: v[i : i + 1] for k, v in hist.items()}, j == 0)
                errors.append(e)
                forward.append(f)
                values.append(q)
        x = np.stack(values)
        assert np.isfinite(x).all() and x.shape == (24, 14, 5)
        assert max(errors) < 5.0e-5 and max(forward) < 1.0e-6, (max(errors), max(forward))
        info[mode] = dict(
            pooled=np.quantile(x, [0.1, 0.5, 0.9], axis=(0, 1)),
            walk=np.median(x, 1),
            block=np.median(x, 0),
            max_grad_gap=max(errors),
            max_replay_gap=max(forward),
        )
        print(
            mode,
            round(time.monotonic() - tic, 1),
            info[mode]["pooled"],
            max(errors),
            max(forward),
            flush=True,
        )
        tables.append(x)
    answer = float(np.median(np.stack(tables)[..., 0]))
    info.update(median=answer, pass_filter=answer >= 0.1, count=len(tables) * 24 * 14)
    print("Median fractional gradient missing", answer, flush=True)
    save("credit_probe", info)


if __name__ == "__main__":
    run()
