"""Acquire causal context, sensory projections, and one actual successor. Original experiment folders are read-only."""

import sys, numpy as np, torch, json, time
from pathlib import Path

R = Path(__file__).resolve().parent
P = R.parent
cache = R / "run"
sys.path.insert(0, str(P / "20261221_ap1_decision"))
import inside as I, outcomes as O
from inside import M, T, DEV, guard, setup

main_data = O.D
other_data = Path.home() / ".cache/saccade_runs/20261218_request_context/data"


def root(g):
    return main_data if g >= 28 else other_data


@torch.inference_mode()
def sensor(b, ob):
    cell = M.window(ob.fix)
    fine = b.spatial_fusion(ob, cell)
    canvas = fine.new_zeros(*fine.shape[:-2], 81, fine.shape[-1]).scatter(
        -2, cell[..., None].expand_as(fine), fine
    )
    mask = fine.new_zeros(*fine.shape[:-2], 81).scatter(-1, cell, 1.0)
    return b.percept_in(
        torch.cat([ob.p.flatten(2).to(fine.dtype), canvas.flatten(2), mask, ob.v.to(fine.dtype)], 2)
    )


@torch.inference_mode()
def capture(m, g):
    f = cache / f"features{g}.npy"
    if f.exists():
        return
    d = root(g)
    meta = dict(np.load(d / f"meta{g}.npz"))
    parts = [np.load(d / f"{g}_{k}.npy", mmap_mode="r") for k in ("p", "g", "v", "fix")]
    length = int(meta["length"].max())
    b = m.belief
    h = np.zeros((24, length, 4, 256), np.float16)
    for i in range(0, 24, 4):
        rows = slice(i, i + 4)
        carry = b.initial(4, DEV)
        rec = m.record.zero(4, DEV)
        for t in range(0, length, 64):
            ix = rows, slice(t, min(length, t + 64))
            get = lambda arr: torch.from_numpy(arr[ix].copy()).to(DEV)
            obs = M.Percept(*[get(v).float() for v in parts[:3]], get(parts[3]).long().clamp(1, 7))
            first = get(meta["first"])
            act = get(meta["act"]).long().clamp_min(0)
            r = get(meta["reward"]).float()
            done = get(meta["done"])
            seq = first.long().cumsum(1).repeat_interleave(2, 1)
            with T.autocast(DEV, m.cfg):
                _, rs = m.record.scan(m.record.input(obs.p, obs.g, obs.fix), first, rec)
                rec = rs[:, -1].clone()
                x = b.tokens(b.percept_embed(obs, rs), r, done, act)
                h0 = x[:, ::2]
                sens = sensor(b, obs)
                dest = []
                for layer in range(3):
                    z, ca = b.mixers[layer](b.norms[layer](x), carry[layer], seq)
                    x = x + z
                    dest.append(ca)
                carry = dest
                h[ix] = torch.stack([x[:, ::2], x[:, 1::2], h0, sens], 2).half().cpu().numpy()
    assert np.isfinite(h).all()
    legal = meta["valid"] & ~meta["first"]
    assert (legal.sum(1) == 5000).all()
    lane, j = np.where(legal)
    assert (j >= 1).all() and not np.any(meta["done"][lane, j - 1])
    assert np.array_equal(meta["life"][lane, j - 1], meta["life"][lane, j])
    out = h[lane, j - 1, :2].reshape(24, 5000, 2, 256)
    fi = f.with_suffix(".tmp.npy")
    np.save(fi, h)
    fi.replace(f)
    fi = cache / f"lower{g}.npy"
    np.save(fi, out)
    print("exported", g, tuple(h.shape), flush=True)


def main():
    setup()
    m = O.model("control", DEV)
    for g in [*range(37, 41), *range(28, 37), *range(9, 13)]:
        guard()
        capture(m, g)


if __name__ == "__main__":
    main()
