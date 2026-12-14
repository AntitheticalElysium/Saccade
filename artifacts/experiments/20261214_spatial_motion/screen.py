"""Same command and history, changing the routed displacement. The opposite branch need not be feasible."""

import json
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import numpy as np
import torch
from saccade import data as D
from .common import OLD, OUT
from .world import live, prev


@contextmanager
def capture(den):
    """Save only first noise-level queries. The cached keys are identical in both scene interventions."""
    queries = {}

    def intercept(i, original):
        def project(*args, **kwargs):
            result = original(*args, **kwargs)
            if i not in queries:
                queries[i] = result[0][:, 0]
            return result

        return project

    with ExitStack() as stack:
        for i, layer in enumerate(b for b in den.blocks if b.temporal):
            stack.enter_context(patch.object(layer.attn, "project", intercept(i, layer.attn.project)))
        yield queries


def attention(qs, st, move):
    # Judge only. Conditional distribution over the last frame's background map, by head.
    ii = torch.as_tensor(prev.CAM.INTERIOR, device=move.device)
    shift = move[:, :, 0] * 9 + move[:, :, 1]
    source = ii[None] + shift
    result = []
    for i, q in sorted(qs.items()):
        k = st.cache["kv"][i][0][:, -1, :, :63]
        raw = (q[:, :, ii].float() @ k.float().transpose(-1, -2)) / q.shape[-1] ** 0.5
        probs = raw.softmax(-1)

        def at(ix):
            return probs.gather(-1, ix[:, None, :, None].expand(-1, raw.shape[1], -1, 1)).squeeze(-1).mean(-1)

        result.append(torch.stack([at(source), at(ii.expand_as(source))], -1))
    return torch.stack(result, 1)


@torch.no_grad()
def run(seed, worlds, iteration=280):
    path = OUT / f"intervention_{seed}_{iteration}.npz"
    if path.exists():
        return
    rows = json.load(open(OLD / "screen_roots.json"))
    lookup = {e.key: e for e in D.load_split(worlds["native"].cfg)["dev"]}
    result = {}

    def save(k, x):
        result.setdefault(k, []).append(x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x))

    for left in range(0, len(rows), 8):
        batch = rows[left : left + 8]
        warm = 40
        c = live.gather(
            worlds["native"],
            [lookup[r["ep"]] for r in batch],
            [r["t"] - warm for r in batch],
            warm + 1,
            84319 + left,
        )
        factual = torch.tensor([r["step"] for r in batch], device="cuda")[:, None]
        alt = torch.tensor([r["alternate"] for r in batch], device="cuda")[:, None]
        save("true", factual[:, 0])
        save("alt", alt[:, 0])
        save("ep", [r["ep"] for r in batch])
        real = (
            c["frames"][:, warm]
            .reshape(len(batch), 9, 7, 9, 7, 3)
            .transpose(2, 3)
            .reshape(len(batch), 81, 147)[:, :63]
            .float()
            / 127.5
            - 1
        )
        bases = {}
        for name, world in worlds.items():
            if name != "correction":
                bases[name] = world.prefix(c, warm, 56111 + left)
            state = bases["native" if name == "correction" else name]
            assert torch.equal(factual, c["position"][:, warm:] - state.xy)
            p = state.p[:, 0].float()
            logits = world.reader(p, state.v[:, 0].float())

            def check(which, x, z):
                for k, v in zip(("tok", "cls", "conf"), live.measured(p, x, logits, z)):
                    save(f"{name}_{which}_{k}", v)

            x, v = world.m.perception.periphery(c["frames"][:, warm])
            check("real", x.float(), world.reader(x.float(), v.float()))
            for which, geometry, scene in [
                ("factual", factual, factual),
                ("alt", alt, alt),
                ("scene", factual, alt),
                ("bank", alt, factual),
            ]:
                s = state.fork()
                with capture(world.den) as queries:
                    x, z, rgb, _, _ = world.generate(
                        s, c, warm, geometry, 91481 + left, scene=scene, advance=False
                    )
                save(f"{name}_{which}_attention", attention(queries, s, factual + alt))
                assert torch.equal(s.bank.frame[0], state.xy + geometry)
                check(which, x, z)
                if which == "factual":
                    pred = x
                save(f"{name}_{which}_effect", (x - pred).square().mean((1, 2)))
                save(f"{name}_{which}_mse", (rgb - real).square().mean((1, 2)))
        if left % 64 == 0:
            print("screen", seed, left + len(batch), flush=True)
    packed = {k: np.concatenate(v) for k, v in result.items()}
    assert np.all(packed["native_scene_effect"] == 0)
    assert np.all(packed["native_bank_effect"] == packed["native_alt_effect"])
    for name in worlds:
        for which in ("factual", "alt", "scene", "bank"):
            good = (
                prev.CAM.DELTA[packed[f"{name}_{which}_tok"]]
                == packed["true" if which == "factual" else "alt"]
            ).all(-1)
            print(seed, name, which, good.mean(), (good & packed[f"{name}_{which}_conf"]).mean(), flush=True)
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **packed)
    temp.replace(path)
