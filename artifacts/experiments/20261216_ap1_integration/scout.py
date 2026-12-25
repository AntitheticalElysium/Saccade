"""Construct panels from recorded outcomes and seen places, before generating anything."""

from .common import Data, G, save, np


def find(D, width=64, steps=5):
    pieces = []
    for i, e in enumerate(G.episode_grids(D.l)):
        t = np.arange(width - 1 + steps, len(e["pos"]) - 1)
        if not len(t):
            continue
        np.array([30, 32, 22, 40])
        dest = e["pos"][t, None] + np.array(list(G.MOVE.values()))[None]
        back = t[:, None] - steps - np.arange(width)[None]
        shift = dest[:, :, None] - e["pos"][back][:, None]
        key = (31 + shift @ [9, 1]).clip(0, 62)
        clear = (
            (abs(shift) <= [3, 4]).all(3)
            & shift.any(3)
            & (e["grid"].reshape(-1, 63)[back[:, None], key] == 0)
        )
        ever = clear.any(2)
        age = clear.argmax(2)
        # Require no geometric sight within the last eight real observations.
        recent = (abs(shift[:, :, :8]) <= [3, 4]).all(3).any(2)
        ready = ever & ~recent
        if not ready.any():
            continue
        t - steps
        eligible = ~D.l["s_sleep"][D.starts[i] + t].astype(bool)
        picked = np.flatnonzero(ready.any(1) & eligible)
        for j in picked:
            pieces.append(
                (
                    i,
                    t[j],
                    int(e["action"][t[j]]),
                    float(e["reward"][t[j]]),
                    *ready[j].astype(int),
                    *age[j],
                    int(np.sum(ever[j])),
                    int(D.l["s_light"][D.starts[i] + t[j]] < 0.5),
                )
            )
    return np.array(pieces)


if __name__ == "__main__":
    d = Data()
    for h in [4, 6]:
        a = find(d, 64, h)
        save("eligible" + str(h), x=a)
        print(
            h,
            len(a),
            len(np.unique(a[:, 0])),
            (a[:, 3] != 0).sum(),
            len(np.unique(a[a[:, 3] != 0, 0])),
            a[:, 4:8].sum(),
            a[:, -1].mean(),
            flush=True,
        )
