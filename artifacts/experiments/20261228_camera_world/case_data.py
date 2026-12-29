"""A measured example, not a rule. All other moments and walks remain in the score."""

from pathlib import Path
import json
import numpy as np
from cross import J


def run():
    index = 11
    who = J.panel[J.INDEX[index]].tolist()
    u, _ = J.motions()
    speed = np.linalg.norm(u[index, 64:128, :2], axis=-1)
    a = np.load(J.ROOT / "lagged-clean.npz")["factor"][:, 64::64, 0]
    assert np.unravel_index(np.argmax(a), a.shape) == (index, 1)
    baseline = np.load(J.ROOT / "forecast-clean.npz")["movement"]
    nll = baseline[index, 65:128, 0::3].sum(-1)
    with np.load(J.addresses.panel) as judge:
        i, t, c = [judge["move_" + n].astype(int) for n in ("maze", "t", "recorded")]
        m = (i == J.INDEX[index]) & (t >= 63) & (t < 127)
        row = np.flatnonzero(m)
        measured = judge["move_motion"][m, c[m]]
        free = judge["move_motion_no_walls"][m, c[m]]
        diff = np.linalg.norm((measured - free)[:, :2], axis=1)
    result = dict(
        maze=who,
        travel=float(speed.mean()),
        max_speed=float(speed.max()),
        sum_speed=float(speed.sum()),
        scales=dict(
            mature=int(a.size), above1=int((a > 1).sum()), median=float(np.median(a)), peak=float(a.max())
        ),
        observed=int(len(row)),
        affected=int((diff > 0.05).sum()),
        nll_baseline=float(nll.mean()),
    )
    Path(__file__).with_name("case_data.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )
    print(result)


if __name__ == "__main__":
    run()
