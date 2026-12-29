"""CPU stress test of the same batch product on three read rounds. No model fitting."""

from pathlib import Path
import json, sys, os
import hashlib

X = Path(__file__).resolve().parent
STAGED = X.parent / "20261227_ap16_mazes"
sys.path.insert(0, str(STAGED))
import test_ap16 as check
from base import M, torch, install, configuration
from refresh import Interval


def compare(a, b):
    x, y = a.double(), b.double()
    return dict(
        max=float((x - y).abs().max()),
        scale=float(y.norm()),
        relative=float((x - y).norm() / y.norm().clamp_min(1.0e-16)),
    )


def once(m, x, p, c, sense, kind, mode):
    m.zero_grad(set_to_none=True)
    b = m.belief
    steps = x.shape[1] // 2
    first = c["first"][:, 8 : 8 + steps].clone()
    if kind == "warm":
        first[:, 0] = False
    seq = first.long().cumsum(1).repeat_interleave(2, 1)
    q = x.detach().clone().requires_grad_(True)
    past = M.Past(
        p.key.detach().clone().requires_grad_(True),
        p.what.detach().clone().requires_grad_(True),
        p.born.clone(),
        p.now.clone(),
    )
    if kind == "empty":
        past.born.fill_(-1)
    current = (*b.initial(2, "cpu")[:-1], past)
    with install(mode):
        # 64 already has the single update. The 256 check executes the
        # exact same publication interval and graph used in this experiment.
        if steps == 64:
            y, end = b(q, current, seq, fresh=first)
        else:
            y, end = Interval(m, sense, c, 8)(q, current, seq, first)
        probe = torch.randn(y.shape, generator=torch.Generator().manual_seed(44))
        loss = (y * probe).sum() / y.numel() ** 0.5
        loss.backward()
    all_grads = {k: a.grad.detach().flatten().clone() for k, a in b.named_parameters() if a.grad is not None}
    output = dict(
        y=y.detach(), key=past.key.grad, what=past.what.grad, x=q.grad, full=torch.cat(list(all_grads.values()))
    )
    for i in range(3):
        select = "recollection.question." + str(i) + "."
        selected = [v for k, v in all_grads.items() if k.startswith(select)]
        emit = [v for k, v in all_grads.items() if k.startswith(select) and not k.startswith(select + "norm.")]
        assert selected and emit
        output[f"round{i + 1}"] = torch.cat(selected)
        output[f"address{i + 1}"] = torch.cat(emit)
        output[f"value{i + 1}"] = past.what.grad.unflatten(-1, (3, -1))[:, :, i]
    for v in output.values():
        assert v is not None and bool(torch.isfinite(v).all())
    return output


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    m = check.model.__wrapped__()
    result = dict(package=hashlib.sha256((STAGED / "package.json").read_bytes()).hexdigest(), tests={})
    p = check.past(m, 13, rows=257, streams=2)
    c, s = check.lived(configuration())
    for length in (64, 256):
        x = check.tokens(37, steps=length, streams=2)
        for case in ("empty", "warm"):
            a = once(m, x, p, c, s, case, "base")
            b = once(m, x, p, c, s, case, "bmm")
            stats = {k: compare(b[k], a[k]) for k in a}
            result["tests"][str(length) + "_" + case] = stats
            print(length, case, "body", stats["y"]["relative"], "gradient", stats["full"]["relative"], flush=True)
            for i in range(1, 4):
                addr, val, group = (stats[k + str(i)]["scale"] for k in ["address", "value", "round"])
                print(i, "all", group, "address", addr, "past values", val, flush=True)
                if length == 64 and case == "empty":
                    assert group > 0 and addr == 0.0 and val == 0.0
                if case == "warm":
                    assert addr > 0 and val > 0
            assert stats["y"]["relative"] < 0.002 and stats["full"]["relative"] < 0.01
            if case == "warm":
                assert all(stats[k + str(i)]["relative"] < 0.01 for k in ["address", "value"] for i in (1, 2, 3))
    assert not torch.cuda.is_initialized()
    (X / "rounds_cpu.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
