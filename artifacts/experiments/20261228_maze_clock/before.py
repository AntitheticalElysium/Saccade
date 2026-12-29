"""Build the forecast strictly from the last posterior and already available motion.
The covariance in a *measurement* update is allowed to use the new image. Only
the separately reconstructed forecast may steer sampling or score a forecast.
"""

import json
import torch
import numpy as np
from place_ref import C, HOME, fixture, calc
from walk3 import coefficients


def prior(net, posterior, covariance, step, first=None):
    A, move = coefficients(step, posterior)
    xy, angle = net.noise(step)
    v = torch.stack((xy, xy, angle), -1)
    mu = posterior + move
    future = A @ covariance @ A.mT + torch.diag_embed(v)
    if first is not None:
        mu = mu.masked_fill(first[..., None], 0.0)
        h = torch.diag_embed(
            net.origin_variance
            if hasattr(net, "origin_variance")
            else v.new_tensor([0.0004, 0.0004, 0.00001])
        )
        future = torch.where(first[..., None, None], h, future)
    return mu, future


def readable(net, x):
    inputs = calc(net, x)[-1]
    post, ps, prior0, cov0, g = inputs
    v = torch.cat((x["x0"][:, None], post[:, :-1]), 1)
    c = torch.cat((x["P0"][:, None], ps[:, :-1]), 1)
    mu, P = prior(net, v, c, x["u"])
    return dict(
        effective=prior0,
        effective_cov=cov0,
        gain=g,
        forecast=mu,
        forecast_cov=P,
        posterior=post,
        posterior_cov=ps,
    )


@torch.no_grad()
def compare(net, x, q):
    y = readable(net, x)
    where = len(x["x0"])
    assert where % 2 == 0
    change = {k: v.clone() for k, v in x.items()}
    # Swap only the observations between mazes in the same size group.
    for k in ("rel", "look", "on"):
        v = x[k][:, q]
        change[k][:, q] = v.unflatten(0, (2, -1)).roll(1, dims=1).flatten(0, 1)
    other = readable(net, change)
    assert not torch.equal(y["posterior"][:, q], other["posterior"][:, q])

    def changes(k):
        val = y[k].double()
        mask = val - other[k].double()
        cur = mask[:, q].flatten(1).norm(dim=1)
        denom = val[:, q].flatten(1).norm(dim=1).clamp_min(1e-12)
        return dict(
            before=float(mask[:, :q].abs().max()),
            now=float(cur.max()),
            relative_mean=float((cur / denom).mean()),
            relative_median=float((cur / denom).median()),
            count=int((cur > 1e-8).sum()),
            later=float(mask[:, q + 1 :].abs().max()),
        )

    log = {k: changes(k) for k in y}
    assert max(v["before"] for v in log.values()) <= 1.0e-6
    for k in ("forecast", "forecast_cov"):
        assert log[k]["now"] == 0.0 and log[k]["later"] > 0.0
    # This costs no different future, just grades the forecast from a genuinely earlier state.
    dist = (y["effective"] - y["forecast"])[..., :2].norm(dim=-1)
    out = dict(
        instant=q,
        metrics=log,
        linearization_error_m=float(dist.mean()),
        max_linearization_error_m=float(dist.max()),
        first_index=q,
    )
    truth = x["true"]
    for k, P in [("effective", "effective_cov"), ("forecast", "forecast_cov")]:
        out[k] = float(C.miss(y[k], y[P], truth).mean())
    return out


if __name__ == "__main__":
    vals = []
    for start, j in ((128, 2), (608, 32), (832, 62)):
        model, data = fixture("cpu", size=24, at=start)
        v = compare(model, data, j)
        v["start"] = start
        vals.append(v)
        print(start, {k: round(f["relative_mean"], 6) for k, f in v["metrics"].items()}, flush=True)
        del model, data
    (HOME / "before.json").write_text(
        json.dumps(vals, indent=1, default=lambda a: np.asarray(a).tolist()) + "\n"
    )
