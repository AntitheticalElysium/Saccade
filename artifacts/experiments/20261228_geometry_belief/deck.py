"""Closed snapshot for controlled interventions in the last mixer of the AP1.6 world."""

import torch
import numpy as np
import time, sys, json
from pathlib import Path
from native import network, M, OUT, GROUPS, PICK

HOME = Path(__file__).resolve().parent
DECK = OUT / "deck"
ORDER = sum(GROUPS.values(), [])
TIMES = PICK[(PICK >= 135) & (PICK <= 935)]
KEYS = ("angle", "ssm", "k", "v")


@torch.no_grad()
def build(net, g, j):
    with np.load(OUT / f"inner2/{g}-{j}.npz") as y:
        st = M.Mamba3Carry(*(torch.from_numpy(y[k]) for k in KEYS))
        x = torch.from_numpy(y["top"]).float()
    # Independent blocks of 64 frames. The starts are from the frozen world.
    buf = torch.nn.functional.pad(x, (0, 0, 0, 2048 - len(x))).reshape(16, 128, -1)
    n, m = net.belief.norms[-1], net.belief.mixers[-1]
    take = 0
    carry = []
    for end in range(14, 128, 16):
        add, st = m(n(buf[:, take:end]), st)
        carry.append(torch.cat([getattr(st, k).flatten(1) for k in KEYS], 1))
        take = end
    S = torch.stack(carry, 1).flatten(0, 1)[(TIMES - 7) // 8]
    raw = torch.from_numpy(np.load(OUT / f"native2/{g}-{j}.npz")["belief"])
    prior = S.half().float()
    state = M.Mamba3Carry(
        *(
            u.reshape(-1, *getattr(st, k).shape[1:])
            for u, k in zip(prior.split([getattr(st, k)[0].numel() for k in KEYS], 1), KEYS)
        )
    )
    z = x[2 * TIMES, None]
    b = net.belief.final_norm(z + m(n(z), state)[0])[:, 0]
    expected = raw[(TIMES - 7) // 8]
    err = float((b - expected).norm() / expected.norm())
    assert err < 0.01
    return dict(carry=S.half().numpy(), x=x.half().numpy()), err


@torch.no_grad()
def run(gs):
    DECK.mkdir(exist_ok=True)
    net, cfg, details = network(2)
    tic = time.monotonic()
    for g in gs:
        if (DECK / f"{g}.json").exists():
            continue
        e = []
        out = None
        for j in range(24):
            data, err = build(net, g, j)
            e.append(err)
            if out is None:
                out = {
                    k: np.lib.format.open_memmap(
                        DECK / f"{k}_{g}.npy", mode="w+", dtype=v.dtype, shape=(24, *v.shape)
                    )
                    for k, v in data.items()
                }
            for k, v in data.items():
                out[k][j] = v
        for a in out.values():
            a.flush()
        del out
        (DECK / f"{g}.json").write_text(json.dumps(dict(source=details["model"], gap=e)))
        print(g, round(max(e), 6), round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    run(list(map(int, sys.argv[1:])) if sys.argv[1:] else ORDER)
