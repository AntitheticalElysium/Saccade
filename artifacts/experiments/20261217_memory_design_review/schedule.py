"""Narrow scheduler check. Real PlaceMemory.solve, fixed synthetic keys and incoming values; no policy or model fit."""

from types import SimpleNamespace
import torch
from saccade.model import PlaceMemory
from .base import save


def test(n):
    torch.manual_seed(28726 + n)
    lag = 5
    width = 16
    prior = torch.zeros(12, width)
    m = SimpleNamespace(stores=[SimpleNamespace(W2_0=prior)], lam=1.0)
    keys, obs, q = [torch.randn(1, n, k, requires_grad=True) for k in (width, 12, width)]
    w = torch.rand(1, n, requires_grad=True)
    inputs = (keys, obs, q, w)

    def run(chunk, detach=False):
        precision = torch.eye(width, dtype=torch.float64)[None]
        state = dict(P=precision, Wd=prior[None], uid=torch.tensor([0]))
        output = []
        for start in range(0, n, chunk):
            at = torch.arange(start, min(start + chunk, n))
            earlier = at - lag
            assert chunk > lag or (earlier < start).all()
            x = earlier.clamp(min=0)
            writes = (earlier >= 0)[None]
            key = keys[:, x]
            v = obs[:, x]
            weight = w[:, x] + 0.3
            slots = torch.zeros((1, len(x) + 1), dtype=torch.long)
            query = torch.cat((q[:, :1], q[:, at]), dim=1)
            read, carried, factors = PlaceMemory.solve(
                m,
                0,
                key,
                v,
                weight,
                writes,
                slots[:, 1:],
                slots,
                torch.ones_like(slots, dtype=torch.bool),
                state,
                query,
                len(x),
            )
            output.append(read[:, 1:])
            if not detach:
                # Rebuild the same continuation while retaining the graph. Forward carry remains exact.
                pc = state["P"]
                ph = pc @ ((key * writes[..., None]).transpose(1, 2).double())
                k = (key * writes[..., None]).double() @ ph
                k = (k + k.transpose(1, 2)) * 0.5 + torch.diag_embed(
                    torch.where(writes, weight.reciprocal(), 1.0).double()
                )
                u = torch.linalg.solve_triangular(
                    torch.linalg.cholesky(k), ph.transpose(1, 2), upper=False
                ).transpose(1, 2)
                p = pc - u @ u.transpose(1, 2)
                carried["P"] = 0.5 * (p + p.transpose(1, 2))
                carried["Wd"] = state["Wd"] + factors["residual"].transpose(1, 2) @ factors["up"].transpose(
                    1, 2
                )
            state = carried
        result = torch.cat(output, 1)
        last = result[:, -1].square().sum()
        grad = torch.autograd.grad(last, inputs)
        return result.detach(), [g.detach() for g in grad]

    full, g = run(n)
    assert (full[:, :lag] == 0).all() and (full[:, lag].abs().sum() > 0)
    assert g[1][0, n - lag - 1].abs().sum() > 0 and g[1][0, n - lag :].abs().sum() == 0
    ans = {}
    for label, size, detach in [("single", 1, False), ("five", 5, False), ("five_detach", 5, True)]:
        a, b = run(size, detach)
        norms = [float((y - x).norm() / x.norm()) for x, y in zip(g, b)]
        err = float((a - full).abs().max())
        assert err < 1e-5
        if detach:
            assert b[1][0, 0].norm() == 0 and g[1][0, 0].norm() > 0
        else:
            assert max(norms) < 1.0e-4
        ans[label] = dict(
            blocks=(n + size - 1) // size,
            max_abs_read_error=err,
            relative_l2_by_key_value_query_weight=norms,
            gradient_norm_first_write=float(b[1][0, 0].norm()),
            reference_first=float(g[1][0, 0].norm()),
        )
    return ans


if __name__ == "__main__":
    data = {str(n): test(n) for n in (64, 256)}
    print(data)
    save("schedule", data)
