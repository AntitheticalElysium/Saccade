"""Score output-only decoders from one factual prefix. Their heads are downstream of every stored key/value."""

import sys

import numpy as np
import torch

from saccade import data as D

from .common import OUT
from .live import World, gather, measured
from .screen import plan


@torch.no_grad()
def main(writer, seed):
    torch.set_num_threads(2)
    kinds = ("innovation", "stationary", "rigid", "centered", "visual")
    if all((OUT / f"screen_{writer}_{seed}_{k}.npz").exists() for k in kinds):
        return
    kinds = [k for k in kinds if not (OUT / f"screen_{writer}_{seed}_{k}.npz").exists()]
    worlds = {k: World(writer, seed, k) for k in kinds}
    primary = worlds[kinds[0]]
    rows = plan()
    lookup = {e.key: e for e in D.load_split(primary.cfg)["dev"]}
    results = {k: {} for k in kinds}
    for left in range(0, len(rows), 8):
        batch = rows[left : left + 8]
        eps = [lookup[r["ep"]] for r in batch]
        n = len(batch)
        warm = 40
        c = gather(primary, eps, [r["t"] - warm for r in batch], warm + 1, 84319 + left)
        root = primary.prefix(c, warm, 56111 + left)
        factual = c["position"][:, warm:] - root.xy
        assert np.array_equal(factual[:, 0].cpu().numpy(), np.array([r["step"] for r in batch]))
        alt = torch.tensor([r["alternate"] for r in batch], device="cuda")[:, None]
        prev = root.p[:, 0].float()
        oldclass = primary.reader(prev, root.v[:, 0].float())
        f = c["frames"][:, warm]
        rp, rv = primary.m.perception.periphery(f)
        rc = primary.reader(rp.float(), rv.float())
        real = f.reshape(n, 9, 7, 9, 7, 3).transpose(2, 3).reshape(n, 81, 147)[:, :63].float() / 127.5 - 1
        for kind, w in worlds.items():

            def save(key, array):
                results[kind].setdefault(key, []).append(array)

            for k, v in zip(("real_tok", "real_cls", "real_conf"), measured(prev, rp.float(), oldclass, rc)):
                save(k, v)
            save("true", factual[:, 0].cpu().numpy())
            save("alternative", alt[:, 0].cpu().numpy())
            save("ep", np.array([r["ep"] for r in batch]))
            for arm, geometry, scene in [
                ("factual", factual, factual),
                ("alternate", alt, alt),
                ("cue_only", factual, alt),
                ("bank_only", alt, factual),
            ]:
                st = root.fork()
                new, cls, rgb, _, _ = w.generate(st, c, warm, geometry, 91481 + left, scene=scene, advance=False)
                for key, arr in zip(("tok", "cls", "conf"), measured(prev, new, oldclass, cls)):
                    save(arm + "_" + key, arr)
                save(arm + "_mse", (rgb - real).square().mean((1, 2)).cpu().numpy())
                if arm == "factual":
                    native = new
                else:
                    save(arm + "_visual_effect", (new - native).square().mean((1, 2)).cpu().numpy())
    for kind, result in results.items():
        np.savez_compressed(
            OUT / f"screen_{writer}_{seed}_{kind}.npz", **{k: np.concatenate(v) for k, v in result.items()}
        )
    print("output screen complete", writer, seed, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
