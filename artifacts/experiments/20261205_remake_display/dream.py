"""A dream in the remake's look: AP1-P v2 (CPU reference backend) warmed on a DEV game's real prefix, then driven by
that game's recorded keys, beside the real game under the same keys. Both panels come from the same renderer: the
real one is the corpus frame, the dream's is remake.js drawing what the readers find in Saccade's own periphery.
python -m artifacts.experiments.20261205_remake_display.dream [--episode E] [--prefix P] [--frames N]"""
import argparse
from pathlib import Path

import imageio
import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.readers import V2_WORLD, StateReader
from artifacts.pacman_display.remake import Remake
from artifacts.pacman_display.state import PAD, Scene
from artifacts.pacman_display.world import WorldSession, load_world

HERE = Path(__file__).resolve().parent
READER = HERE / "run" / "display_ghosts.pt"                             # the ghost refit (ghosts.py)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int)
    ap.add_argument("--prefix", type=int, default=96)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1205)
    args = ap.parse_args()
    torch.set_num_threads(4)
    reader = StateReader(READER)
    model, cfg = load_world(V2_WORLD, torch.device("cpu"), reader.world_sha256)
    eps = D.load_split(cfg)["dev"]
    rng = np.random.default_rng(args.seed)
    e = args.episode
    if e is None:                                                       # a game still in play past the dream's end
        e = next(i for i in rng.permutation(len(eps)) if eps[i].T > args.prefix + args.frames
                 and D.episode_fields(eps[i])["game_state"][args.prefix - 1] == 0)
    f = D.episode_fields(eps[e])
    world = WorldSession(model, cfg, eps, e, args.prefix, args.seed)
    level = int(f["level"][args.prefix - 1])
    scene, remake = Scene(level, world.score), Remake(level, 0)
    real = D.frames_of(eps[e], args.prefix - 1, min(args.prefix + args.frames - 1, eps[e].T))[:, :, PAD:PAD + 224]
    real = np.concatenate([real, np.zeros((args.frames + 1 - len(real), 288, 224, 3), np.uint8)])   # the real game over
    r = reader.read(world.initial_tokens[None])[0]
    panels, tokens, rewards = [], [world.initial_tokens.numpy()], []
    for t in range(args.frames + 1):
        dream = remake.draw(scene.step(r, rewards[-1] if rewards else 0))
        panels.append(np.concatenate([real[t], np.zeros((288, 8, 3), np.uint8), dream], 1))
        if t == args.frames or world.terminal:
            break
        obs = world.step(int(f["actions_taken"][min(args.prefix - 1 + t, eps[e].T - 1)]))
        tokens.append(obs.periphery.numpy()), rewards.append(obs.reward)
        r = reader.read(obs.periphery[None], previous=r["pac"])[0]
        if t % 50 == 0:
            print(f"frame {t}: score {scene.score}, phase {r['phase']}, lives {r['lives']}", flush=True)
    remake.close()
    name = f"dream_{eps[e].key}_{args.prefix}"
    np.savez(HERE / "run" / f"{name}.npz", tokens=np.stack(tokens), rewards=np.array(rewards), episode=e, prefix=args.prefix)
    imageio.mimwrite(HERE / "run" / f"{name}.mp4", [np.kron(p, np.ones((2, 2, 1), np.uint8)) for p in panels], fps=10,
                     quality=9, macro_block_size=8)
    print(name, len(panels), "frames")


if __name__ == "__main__":
    main()
