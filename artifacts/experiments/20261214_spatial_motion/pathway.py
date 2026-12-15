"""Post-screen audit. Does redirecting the temporal read survive the physical diffusion steps?"""

from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import json, sys
import torch
import numpy as np
from saccade import data as D
from .common import OUT, OLD
from .world import World, live, prev


@contextmanager
def capture(den):
    K = 4

    def attach(i, orig):
        def record(*args):
            out = orig(*args)
            if len(qk[i]) < K:
                qk[i].append((out[0][:, 0], out[1][:, 0]))
            return out

        return record

    with ExitStack() as hooks:
        qk = {}
        for i, b in enumerate(layer for layer in den.blocks if layer.temporal):
            assert b.past
            qk[i] = []
            hooks.enter_context(patch.object(b.attn, "project", attach(i, b.attn.project)))
        clean = []
        hook = den.out[0].register_forward_hook(
            lambda mod, inp, res: clean.append(res[:, 0]) if len(clean) < K else None
        )
        hooks.callback(hook.remove)
        yield qk, clean


def readout(den, cache, qk, offset):
    # Full physical-query denominator, all previous frames, current physical keys only.
    cells = torch.as_tensor(prev.CAM.INTERIOR, device=offset.device)
    shifted = cells[None] + offset[:, 0, None] * 9 + offset[:, 1, None]

    def scores(i, q, k):
        old = cache["kv"][i][0]
        B, F, H, N, C = old.shape
        keys = torch.cat([old.transpose(1, 2).flatten(2, 3), k.index_select(-2, den.phys)], 2)
        mass = (q[:, :, cells].float() @ keys.float().transpose(-2, -1) / C**0.5).softmax(-1)
        recent = mass[..., (F - 1) * N : F * N]

        def at(x):
            return recent.gather(-1, x[:, None, :, None].expand(-1, H, -1, 1)).squeeze(-1)

        return torch.stack(
            (at(shifted), at(cells.expand_as(shifted)), recent.sum(-1), mass[..., : F * N].sum(-1)), -1
        ).mean(-2)

    return torch.stack(
        [torch.stack([scores(i, q, k) for q, k in entries], 1) for i, entries in qk.items()], 1
    )


@torch.no_grad()
def main(seed):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.32)
    dest = OUT / f"pathway_{seed}.npz"
    if dest.exists():
        return
    rows = json.load(open(OLD / "screen_roots.json"))
    reference = dict(np.load(OUT / f"intervention_{seed}_280.npz"))
    data = {}
    w = World(seed, "spatial")
    assert w.cfg["edm"]["sampler"]["steps"] == 4
    lookup = {e.key: e for e in D.load_split(w.cfg)["dev"]}
    for left in range(0, len(rows), 8):
        batch = rows[left : left + 8]
        warm = 40
        c = live.gather(
            w, [lookup[r["ep"]] for r in batch], [r["t"] - warm for r in batch], warm + 1, 84319 + left
        )
        state = w.prefix(c, warm, 56111 + left)
        f = torch.tensor([r["step"] for r in batch], device="cuda")[:, None]
        alt = torch.tensor([r["alternate"] for r in batch], device="cuda")[:, None]
        for label, scene in [("factual", f), ("scene", alt), ("alt", alt)]:
            with capture(w.den) as (qk, clean):
                new, _, _, _, _ = w.generate(
                    state.fork(),
                    c,
                    warm,
                    alt if label == "alt" else f,
                    91481 + left,
                    scene=scene,
                    advance=False,
                )
            mass = readout(w.den, state.cache, qk, (f + alt)[:, 0])
            pred = (
                torch.stack(clean, 1)
                .float()
                .clamp(
                    -w.cfg["perception"]["periphery"]["tanh_clamp"],
                    w.cfg["perception"]["periphery"]["tanh_clamp"],
                )
            )
            torch.testing.assert_close(new, pred[:, -1], atol=1.e-6, rtol=1.e-6)
            decision = prev.CAM.shifts(state.p.float(), pred).argmin(-1)
            assert np.array_equal(decision[:, -1], reference[f"spatial_{label}_tok"][left : left + 8])
            for field, x in [("mass", mass.cpu().numpy()), ("decision", decision)]:
                data.setdefault(label + "_" + field, []).append(x)
    np.savez_compressed(dest, **{k: np.concatenate(x) for k, x in data.items()})
    print("Independent replay and clean estimate checks passed", seed, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
