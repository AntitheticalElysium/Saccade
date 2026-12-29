"""Check all paths through one stored comparison without opening learned directional responses."""

import numpy as np
from base29 import TR, GPU, HERE, torch, sha, save
import core29 as C
import boundary29 as B
import physical29 as J


def verify():
    if GPU:
        TR.pin_kernels()
    model, _, _ = C.constants(194)
    mode = "good"
    entries = sorted(B.evidence(mode).values(), key=lambda x: x["t"])[:2]
    results = {}
    for label in ("active", "direct", "local"):
        head = C.frame29.Estimate(label, 1.0).to(C.DEV)
        for m in [head.change[-1], head.listen, head.express, head.mass[-1]]:
            torch.nn.init.normal_(m.weight, std=0.08)
        row = C.Arm("test", mode=label, power=1)
        z, gap = B.evaluate(model, head, row, entries, mode)
        response = z[:, 1:, :4] - z[:, :1, :4]
        active = float(np.abs(response[:, :, :2]).max())
        fixed = float(np.abs(response[:, :, 2:]).max())
        prior = float(np.abs(z[:, :, 5:]).max())
        assert active > 0 and prior == 0
        if label == "direct":
            assert fixed == 0
        elif label == "local":
            assert np.array_equal(response[:, :, :2], response[:, :, 2:])
        else:
            assert fixed > 0
        results[label] = dict(active=active, held=fixed, prior=prior)
        print(label, results[label], flush=True)

    # A 1 m displacement across a known line, halved after the update, with no tangential evidence.
    # The post vector is evaluated on the original dates and in the same camera in both cases.
    d = J.dates[12] - J.dates[120]
    h = np.zeros((150, 2, 24))
    h[121, 0] = -0.5 * d / (d @ d)
    ground = np.zeros((150, 3))
    seen = ground.copy()
    seen[12] = [1.0, 0.2, 0.0]
    source = dict(t=np.array([120]), s=np.array([12]), axis=np.eye(2)[None])
    error = B.passive(h, seen, ground, source)
    assert np.allclose(error, np.array([[[1.0, 0.2], [0.5, 0.2]]]))
    save(
        "boundary_check_" + C.DEV.type,
        dict(verified=results, source=sha(HERE / "boundary29.py"), proof=sha(__file__)),
    )


if __name__ == "__main__":
    verify()
