"""Compare real chunk training against the blind reward replay with and without an actual sensory input."""

import json
import numpy as np
from base29 import HERE, sha, save, torch, GPU, TR
import core29 as C
import pay29 as P


@torch.no_grad()
def check():
    if GPU:
        TR.pin_kernels()
    arm = C.Arm("test", power=1.0)
    eng = C.Engine(arm)
    eng.net.eval()
    original = C.block([(10, 0, "good", 28439), (10, 4, "poor", 28439)])
    r = original[0]["reward"][:, C.P :]
    positive = (r > 0).nonzero()
    assert len(positive)
    # Include at least one positive and one crossing of a training boundary.
    t = max(min(1001, 64 * (1 + int(positive[:, 1].min()) // 64)), 128)
    data = C.block([(10, 0, "good", 28439), (10, 4, "poor", 28439)], total=t)
    snapshot = P.prices(eng.net, eng.head, arm, data, False)
    gen = torch.Generator(device=C.DEV).manual_seed(483)
    eng.head.listen.weight.copy_(
        torch.randn(eng.head.listen.weight.shape, generator=gen, device=C.DEV) * 0.017
    )
    actual = P.prices(eng.net, eng.head, arm, data, True)
    silent = P.prices(eng.net, eng.head, arm, data, False)
    assert np.array_equal(snapshot, silent)
    sensitivity = np.max(np.abs(actual - silent))
    assert sensitivity > 1.0e-5
    ctx = C.zeros(2, t, eng.net, C.DEV)
    keys = []
    for n in range(0, t, 64):
        nt = min(t - n, 64)
        ctx, terms = eng.forward(ctx, data, n, nt, n // 64, np.array([True, False]), backward=False)
        true = float(terms["reward_forecast_1"])
        a = max(0, n - 1)
        total = -actual[:, a : n + nt - 1, 0].mean()
        delta = abs(total - true)
        keys.append(float(delta))
    # Taking away an outcome cannot change the earlier forecast of it.
    i, j = positive[int(positive[:, 1].argmin())]
    data[0]["reward"][i, C.P + j] = 0.0
    masked = P.prices(eng.net, eng.head, arm, data, True)
    zero = abs(float(masked[i, j - 1, 1] - actual[i, j - 1, 1]))
    assert max(keys) < 1.0e-5 and zero == 0, (keys, zero)
    print("timing", keys, sensitivity, zero, flush=True)
    save(
        "pay_pre_" + C.DEV.type,
        dict(
            steps=t,
            comparison=keys,
            change=sensitivity,
            same_step=zero,
            source=sha(HERE / "pay29.py"),
            proof=sha(__file__),
        ),
    )


if __name__ == "__main__":
    check()
