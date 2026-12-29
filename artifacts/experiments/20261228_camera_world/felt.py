"""How much evidence of measurement quality already exists in the native movement forecast?
Lagged, diagnostic only. The preceding frame's head is not used by the live estimator.
"""

import contextlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch
import numpy as np
import judge as J
from combined import D, INDEX, panel
from grade import ci

HERE = Path(__file__).parent.resolve()
ROOT = J.ROOT


def capture(original):
    @contextlib.contextmanager
    def scope(net):
        with original(net) as results:
            raw = J.R.M.shortcut_loss

            def extract(den, x, actions, *a, **kw):
                out = raw(den, x, actions, *a, **kw)
                # The action into t is the one requested at t-1. No term
                # predicting it was calculated from the image at t.
                hidden = kw["hidden"][0]
                u = net.current_segment.blocks[0].u
                b, n = u.shape[:2]
                taken = actions[:, 9:].reshape(-1).clamp(min=0)
                tok = hidden[:, 8:-1].flatten(0, 1).detach()
                prev = u[:, :-1].reshape(-1, 3)
                obs = u[:, 1:].reshape(-1, 3)
                head = net.movement
                h = head.features(tok, taken, prev)
                edges = (
                    head.lo[:, None]
                    + (torch.arange(head.bins, device=obs.device) + 0.5) * head.width[:, None]
                )
                level = ((obs - head.lo) / head.width).floor().long().clamp(0, head.bins - 1)
                measures = []
                for j in range(3):
                    logits = head.logits(h, j, obs[:, :j]).float()
                    dist = logits.softmax(-1)
                    ce = -logits.log_softmax(-1).gather(1, level[:, j : j + 1])[:, 0]
                    pred = (dist * edges[j]).sum(-1)
                    sigma = (
                        (dist * (edges[j] - pred[:, None]).square()).sum(-1) + head.width[j].square() / 12
                    ).sqrt()
                    error = (obs[:, j] - pred).abs()
                    measures.extend([ce, error, error / sigma])
                values = torch.stack(measures, -1).view(b, n - 1, -1).float()
                results["movement"] = torch.nn.functional.pad(values, (0, 0, 1, 0), value=-1.0)
                return out

            with patch.object(J.R.M, "shortcut_loss", extract):
                yield results

    return scope


def measure():
    # Preserve every input and all labels from the pilot grade. Only the
    # diagnostics and output file names differ.
    class PathMapping:
        def __truediv__(self, s):
            return ROOT / (s.replace("pilot-", "forecast-") if str(s).endswith(".npz") else s)

    with patch.object(J, "ROOT", PathMapping()), patch.object(J, "get_info", capture(J.get_info)):
        J.run("pilot", ["clean", "intact"])


def rank(a, b):
    # Rank independent clean and impaired mazes at a common
    # natural time and pair-resample the underlying visits.
    effect = np.sign(b[:, None] - a[None, :]).mean(2) * 0.5 + 0.5
    n = len(a)
    idx = np.random.default_rng(772).integers(n, size=(5000, n))
    h = np.stack([np.bincount(i, minlength=n) for i in idx]) / n
    w = ((h @ effect) * h).sum(1)
    return [effect.mean(), *np.quantile(w, [0.025, 0.975])]


def report():
    files = [np.load(ROOT / ("forecast-" + s + ".npz")) for s in ("clean", "intact")]
    actual = [np.load(ROOT / ("pilot-" + s + ".npz")) for s in ("clean", "intact")]
    gaps = {
        k: max(float(np.abs(x[k] - y[k]).max()) for x, y in zip(files, actual))
        for k in ("g1", "prior", "cell", "post")
    }
    marks = [v["movement"] for v in files]
    v0, v1 = marks
    valid = np.arange(1001) % 64 != 0
    assert (
        np.all(v0[:, ~valid, :] == -1.0) and (v0[:, valid, :] >= 0.0).all() and (v1[:, valid, :] >= 0.0).all()
    )
    clean, poor = J.motions()
    from teach import getrows

    u = getrows(list(D.SPLIT["dev"]), "walkprior").numpy()
    subset = panel[INDEX]
    expected = u[(subset[:, 0] - 2) * 24 + subset[:, 1]]
    detail = {}
    for length in (1, 8, 32, 64, 256):
        offset = np.random.default_rng(110).integers(1, 1002 - length, size=256)
        steps = np.arange(length)[None, :] + offset[:, None]
        good = valid[steps] & (np.arange(256)[:, None] >= 0)

        def avg(v):
            window = v[:, steps]
            return (window * good).sum(-1)[:, good.any(1)] / good.sum(1)[good.any(1)]

        def comparisons(v, u):
            return dict(
                nll=avg(v[..., 0::3].sum(-1)),
                surprise=avg((v[..., 2::3] ** 2).sum(-1)),
                angle=avg(v[..., 7] ** 2),
                step=avg((v[..., [1, 4]] ** 2).sum(-1)),
                optical_angle=avg((u[..., 2] - expected[..., 2]) ** 2),
                optical_step=avg(((u[..., :2] - expected[..., :2] * 1.1159) ** 2).sum(-1)),
            )

        a, b = comparisons(v0, clean), comparisons(v1, poor)
        detail[length] = {j: rank(a[j], b[j]) for j in a}
        print(length, {j: round(x[0], 4) for j, x in detail[length].items()})
    table = dict(
        steps=int(valid.sum() * 24),
        gaps=gaps,
        test=detail,
        means={
            k: ci(f["movement"][:, valid, 0::3].sum(-1).mean(-1)) for k, f in zip(("clean", "poor"), files)
        },
    )
    (HERE / "movement_info.json").write_text(
        json.dumps(table, indent=1, allow_nan=False, default=lambda x: x.item()) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        measure()
    else:
        report()
