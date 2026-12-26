"""Which forecast mass changes when the world evidence comes from different donors?
CPU and DEV only. No dynamics or realized payoff fed into forecast.
"""

import torch
import numpy as np
from cpu_mamba import R, D, load, NEW, E, NAME, note
from cross import prep, newask, oldask, stacked
from design import groups, meta


def forecast(model, ev, donor, bins):
    b = model.belief
    x = (newask if NEW else oldask)(b, ev, None if donor is None else donor["theta"], "foreign")
    y = b.final_norm(stacked(b, ev, x, 3, 6))
    pred = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1) * (~ev["c"]["first"])[..., None]
    reward = ev["c"]["reward"][0]
    h = model.outcome.features(pred[0], None)
    lp = model.outcome.bin_logp(h)
    keep = ~ev["c"]["first"][0]
    return lp[keep][:, bins].numpy(), lp.gather(-1, model.outcome.bin_of(reward)[:, None])[keep, 0].numpy()


@torch.no_grad()
def main():
    modes, g = groups()
    splits = g["zombie_damage"]
    base = np.load(D / f"forecast_{NAME}_{E}.npz")
    names = base["names"].tolist()
    stored = base["values"]
    model, cfg = load()
    bins = model.outcome.bin_of(-0.1 * torch.arange(6))
    assert len(bins.unique()) == 6
    note("bins", bins.tolist(), model.outcome.bin_value[bins].tolist())
    all = np.full((144, 4, 2520, 6), np.nan, dtype=np.float32)
    for gno, got in enumerate(splits):
        dest = R / f"amount_{NAME}_{E}_{gno}.npz"
        if dest.exists():
            r = np.load(dest)
            np.testing.assert_array_equal(r["got"], got)
            all[got] = r["values"]
            continue
        sizes = meta0[got]
        evs = [prep(model, cfg, int(i)) for i in got]
        for n, i in enumerate(got):
            for k, branch in enumerate(("zombie_damage_same", "zombie_damage_other", "own", "none")):
                src = n ^ (k + 1) if k < 2 else n
                assert k >= 2 or got[src] == modes[branch][i] and ((sizes[n] == sizes[src]) == (k == 0))
                v, s = forecast(model, evs[n], evs[src] if k != 3 else None, bins)
                err = abs(s - stored[i, names.index(branch), :, 0])
                assert err.mean() < 0.0001, (n, i, k, err.max(), err.mean())
                all[i, k] = v
        del evs
        assert np.isfinite(all[got]).all()
        with dest.with_suffix(".work").open("wb") as f:
            np.savez_compressed(f, values=all[got], got=got)
        dest.with_suffix(".work").replace(dest)
        note("group", gno + 1, "worlds", got.tolist(), "amounts", sizes.tolist())
    np.savez_compressed(D / f"amount_{NAME}_{E}.npz", values=all, groups=splits, bins=bins.numpy())
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    meta0 = meta()["zombie_damage"].astype(int)
    main()
