"""Replay the old screen verbatim, matching camera reads, position, command, noise and gaze."""

import argparse, json, time
import numpy as np
import torch
from saccade import data as D
from .core import World, OUT, live, old, B, dump


@torch.no_grad()
def run(seed, arm, variants):
    torch.set_num_threads(2)
    worlds = {v: World(seed, arm, v) for v in variants if not (OUT / f"screen_{seed}_{arm}_{v}.npz").exists()}
    if not worlds:
        return
    first = next(iter(worlds.values()))
    roots = json.load(open(B.OLD / "screen_roots.json"))
    eps = {e.key: e for e in D.load_split(first.cfg)["dev"]}
    original = dict(np.load(B.OUT / f"intervention_{seed}_280.npz"))
    raw = {v: {} for v in worlds}
    t0 = time.monotonic()
    for l in range(0, len(roots), 8):
        rows = roots[l : l + 8]
        c = live.gather(first, [eps[r["ep"]] for r in rows], [r["t"] - 40 for r in rows], 41, 84319 + l)
        base = first.prefix(c, 40, 56111 + l)
        truth = torch.tensor([r["step"] for r in rows], device="cuda")[:, None]
        alt = torch.tensor([r["alternate"] for r in rows], device="cuda")[:, None]
        assert torch.equal(truth, c["position"][:, 40:] - base.xy)
        assert np.array_equal(alt[:, 0].cpu().numpy(), original["alt"][l : l + 8])
        prev = base.p[:, 0].float()
        cl = first.reader(prev, base.v[:, 0].float())
        rgb0 = (
            c["frames"][:, 40]
            .reshape(len(rows), 9, 7, 9, 7, 3)
            .transpose(2, 3)
            .reshape(len(rows), 81, 147)[:, :63]
            .float()
            / 127.5
            - 1
        )
        for name, w in worlds.items():
            for tag, geom, scene in [
                ("fact", truth, truth),
                ("alt", alt, alt),
                ("scene", truth, alt),
                ("bank", alt, truth),
            ]:
                state = base.fork()
                x, cls, rgb, _, _ = w.generate(state, c, 40, geom, 91481 + l, scene=scene, advance=False)
                assert w.adapter.context is None
                tok, lab, conf = live.measured(prev, x, cl, cls)
                for k, y in dict(
                    tok=tok, cls=lab, conf=conf, mse=(rgb - rgb0).square().mean((1, 2)).cpu().numpy()
                ).items():
                    raw[name].setdefault(tag + "_" + k, []).append(y)
        if l % 64 == 0:
            print(seed, arm, l + len(rows), time.monotonic() - t0, flush=True)
    for name in worlds:
        a = {k: np.concatenate(y) for k, y in raw[name].items()}
        for k in ("true", "alt", "ep"):
            a[k] = original[k]
        z = {}
        for tag in ("fact", "alt", "scene", "bank"):
            good = (old.CAM.DELTA[a[tag + "_tok"]] == a["true" if tag == "fact" else "alt"]).all(-1) & a[
                tag + "_conf"
            ]
            z[tag] = int(good.sum())
            if tag == "fact":
                actual = good
            else:
                z[tag + "_both"] = int((actual & good).sum())
        z["mse_pct"] = 100 * (float(a["fact_mse"].mean()) / float(original[arm + "_factual_mse"].mean()) - 1)
        path = OUT / f"screen_{seed}_{arm}_{name}.npz"
        np.savez_compressed(path, **a)
        dump(path.with_suffix(".json"), z)
        print(seed, arm, name, z, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("arm")
    parser.add_argument("variants", nargs="+")
    run(**vars(parser.parse_args()))
