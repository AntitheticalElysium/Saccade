"""Known input for the broader motor cue and the primary scorer's reproduction check."""

import numpy as np
import torch
from look_rank import learn
from messages import compare
from decisions import stats


def samples(n, seed):
    g = np.random.default_rng(seed)
    x = g.standard_normal((n, 49, 512)).astype("f")
    x[:, :, :64] = np.arange(49)[None, :, None] / 49
    bit = g.choice([-1.0, 1.0], n)
    s = bit[:, None] * np.linspace(-0.5, 0.5, 49)[None, :]
    population = np.broadcast_to(bit[:, None, None], (n, 8, 256)).copy()
    uniform = np.full((n, 49), 1.0 / 49.0)
    return dict(
        episode=np.arange(n),
        features=x,
        t=np.arange(n) % 100,
        belief=g.standard_normal((n, 256)),
        target=np.stack((s, s / 2), 1),
        intent=population[:, 0],
        population=population,
        proposal=g.standard_normal((n, 17)),
        accuracy=np.stack((s, s), 1) > 0,
        predictive=uniform,
    )


def test():
    torch.set_num_threads(1)
    a, b = samples(160, 742), samples(96, 771)
    p, _ = learn(a, b, epochs=5)
    ref, raw = compare(a, b, 5)
    for name in ("intent", "belief"):
        for j, k in enumerate((name, name + "_swap")):
            np.testing.assert_allclose(p[k], raw[name][:, j], atol=1e-7, rtol=1e-7)
    assert ref["measurement"]["population"]["correct_minus_swap"][0] > 0.2
    assert ref["measurement"]["both"]["correct_minus_swap"][0] > 0.2
    print("primary and independent replications agree")
    y = np.arange(51) % 17
    data = dict(agent=np.zeros((len(y), 8, 3, 17)), action=y, best=y, prob=np.eye(17)[y])
    data["agent"][np.arange(len(y)), 6, :, y] = 1.0
    r = stats(data)
    assert np.all(r["accuracy"][:, 6] == 1) and np.allclose(r["nll"], r["teacher_kl"])
    print("eight-controller scores OK")


if __name__ == "__main__":
    test()
