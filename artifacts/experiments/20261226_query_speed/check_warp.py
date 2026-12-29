"""Compare each gradient to the stable same-list reference before measuring whole learner."""

from base import AS, DIR, WORLD, torch
from tuning import fixture
import check_local as t
from gpu_checks import interval
import warp, os, json


def run(m, ck, b, n, delta):
    args, a = fixture(m, ck, n, b, delta)
    y, c, f, none, l, key, km, v, *ix = args
    x = [x0.detach().requires_grad_() for x0 in args[:5]]
    new = a["NEW"]
    cap = int(key.size(0) // (b * a["NS"]))
    last = int(ix[1][n - 1]) + 1
    st = slice(last - new, last)
    fresh = [u.view(b, cap, -1)[:, st].reshape(b, new, -1, u.size(-1)).clone().requires_grad_() for u in (key, km, v)]
    fresh[1] = fresh[1].squeeze(2).detach().requires_grad_()
    inputs = (*x, *args[5:], 4, n, *fresh)
    grad = torch.randn(len(y), 4, 16, device=y.device), torch.randn_like(l)
    grad[1][:, :, a["PAIR"] + 2 :] = 0
    original = AS._recall

    def both():
        out = AS.Recall.apply(*inputs)
        grads = torch.autograd.grad(out, x + fresh, grad)
        return [*(a.detach() for a in out), *grads]

    before = both()
    ret = {"original": interval(both, n=11, m=2)}
    check = AS._recall = warp.Run(original)
    try:
        after = both()
        assert check.uses == [1, 1], (check.uses, check.other)
        for i, (u, v) in enumerate(zip(before, after)):
            assert torch.isfinite(v).all()
            d = ret[f"output_{i}"] = t.rel(u.float(), v.float())
            if d["rel"] > 1e-4:
                print("large gradient error", i, d)
        for nthreads in (64, 128, 256):
            os.environ["QS_THREADS"] = str(nthreads)
            ret[str(nthreads)] = interval(both, n=11, m=2)
    finally:
        AS._recall = original
        os.environ.pop("QS_THREADS", None)
    print("warp", n, b, ret["original"], ret["128"], max(v["rel"] for k, v in ret.items() if k.startswith("output_")))
    return ret


if __name__ == "__main__":
    t.dev = torch.device("cuda")
    torch.manual_seed(20261226)
    w, mo, f, cfg, c = t.load()
    res = {}
    for args in [(4, 72, 340), (8, 72, 0), (2, 264, 0)]:
        res[str(args)] = run(w, c, *args)
        (DIR / f"warp_{WORLD}.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
