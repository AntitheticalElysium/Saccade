"""Existing code only. Compare pending values from identical recorded evidence, changing the current place read."""

from pathlib import Path
from importlib import import_module
import json
import numpy as np
import torch

root = Path(__file__).resolve().parent
C = import_module("artifacts.experiments.20261217_phase1_evidence.common")
M = C.M


def load(p):
    return torch.load(p, weights_only=True, map_location="cpu", mmap=True)


@torch.no_grad()
def run():
    ck = torch.load(C.CK, weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    model = M.M0(cfg).eval()
    model.load_state_dict(ck["model"])
    out = []
    for path in sorted(C.RUN.glob("site_*.pt")):
        snap = load(path)
        t, e = snap["t"], snap["e"]
        enc = load(C.RUN / f"encoded_{e:04d}.pt")
        b = 5

        def stack(x):
            return torch.stack([x] * b)

        fix = stack(enc["fix"][t : t + 1])
        pos = stack(snap["pos"])
        command = stack(snap["cmd"])
        clock = torch.full_like(command, t)
        bank = C.RR.initial_bank(model, pos, clock, torch.ones_like(clock), fix)
        # Row 0 factual, 1 empty prior, 2 unchanged repeat, 3 empty only at store 0, 4 fresh noise.
        for j in range(4):
            for k in [0, 2, 4] if j == 0 else [0, 2, 3, 4]:
                bank.values[j][k, 0] = snap["read"][j].flatten()
        cache = dict(t=t, kv=[(stack(k).float(), stack(v).float()) for k, v in snap["cache"]["kv"]])
        obs = tuple(stack(enc[k][t : t + 1].float()) for k in ("p", "g", "v"))
        draws = M.context_noise(
            obs,
            cfg["edm"]["shortcut"]["context_signal"] / model.denoiser.k_max,
            torch.Generator().manual_seed(2026121800 + snap["i"]),
        )
        for x in draws:
            x[1:4] = x[0:1].clone()
        M.context_pass(
            model.denoiser,
            obs,
            command,
            (model.belief.memory(stack(snap["bp"])), stack(snap["rec"])),
            fix,
            cache,
            cfg,
            place=bank,
            prepared=draws,
            pos=pos,
        )
        keys, value, weight = [torch.stack(v, 1).squeeze(2) for v in zip(*bank.pending[0][0])]
        assert torch.isfinite(value).all() and torch.isfinite(weight).all()
        assert torch.equal(keys[0], keys[1])
        assert torch.equal(value[0], value[2]) and torch.equal(weight[0], weight[2])
        assert torch.equal(value[0, 0], value[1, 0])
        denom = value[0].norm(dim=-1).clamp_min(1e-10)
        ix = [1, 2, 3, 4]
        out.append(
            dict(
                e=e,
                t=t,
                id=snap["i"],
                dv=((value[ix] - value[0]).norm(dim=-1) / denom).numpy(),
                dw=(((weight[ix] - weight[0]) / weight[0]).abs()).numpy(),
            )
        )
    assert len(out) == 436
    raw = {k: np.stack([s[k] for s in out]) for k in out[0]}
    np.savez_compressed(root / "feedback.npz", **raw)
    result = dict(n=len(out), games=len(np.unique(raw["e"])))
    for j, name in enumerate(["empty", "repeat", "empty_first_only", "new_noise"]):
        result[name] = {}
        for k in ("dv", "dw"):
            x = raw[k][:, j]
            result[name][k] = dict(
                median=np.median(x, 0).tolist(),
                q90=np.quantile(x, 0.9, axis=0).tolist(),
                changed=(x > 0).sum(0).tolist(),
            )
    (root / "feedback.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    run()
