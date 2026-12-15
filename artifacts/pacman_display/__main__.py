"""Play AP1-P v2 in imagination, shown exactly as the remake Saccade learned from draws it.

The world is warmed on a DEV game's real frames, then every frame is dreamed from the held key alone. The readers
(readers.py) turn each dreamed periphery into the game's state, which the remake's own renderer draws (remake.js);
nothing is fed back to the world. Arrows / WASD steer, Space pauses, R restarts, Esc quits.
.venv/bin/python -m artifacts.pacman_display [--device cuda] [--episode E] [--prefix P] [--record out.mp4]"""

import argparse
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame as pg
import torch

from saccade.data import episode_fields, load_split

from .readers import EXPERIMENTS, V2_WORLD, StateReader
from .remake import Remake
from .state import Scene
from .world import WorldSession, load_world

READER = EXPERIMENTS / "20261205_remake_display" / "run" / "display_ghosts.pt"   # display_detail.pt + the ghost refit
KEYS = {pg.K_UP: 1, pg.K_w: 1, pg.K_LEFT: 2, pg.K_a: 2, pg.K_DOWN: 3, pg.K_s: 3, pg.K_RIGHT: 4, pg.K_d: 4}
SCALE = 3


class Controls:
    """The most recent key still held; released on focus loss."""

    def __init__(self):
        self.held = []

    def event(self, event):
        if event.type == pg.WINDOWFOCUSLOST:
            self.held.clear()
        elif event.type == pg.KEYDOWN and event.key in KEYS and event.key not in self.held:
            self.held.append(event.key)
        elif event.type == pg.KEYUP and event.key in self.held:
            self.held.remove(event.key)

    @property
    def command(self):
        return KEYS[self.held[-1]] if self.held else 0


class Game:
    """A world session, its scene and the renderer: one dreamed frame per command."""

    def __init__(self, model, cfg, reader, remake, episodes, args, high=0):
        f = episode_fields(episodes[args.episode])
        self.world = WorldSession(model, cfg, episodes, args.episode, args.prefix, args.seed)
        self.scene = Scene(int(f["level"][args.prefix - 1]), self.world.score, high)
        self.reader, self.remake = reader, remake
        self.read = reader.read(self.world.initial_tokens[None])[0]
        self.frame = remake.draw(self.scene.step(self.read))

    def step(self, command):
        obs = self.world.step(command)
        self.read = self.reader.read(obs.periphery[None], previous=self.read["pac"])[0]
        self.frame = self.remake.draw(self.scene.step(self.read, obs.reward))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=V2_WORLD)
    ap.add_argument("--reader", type=Path, default=READER)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--episode", type=int, default=0, help="DEV game whose real frames warm the world")
    ap.add_argument("--prefix", type=int, default=96, help="real frames before the dream starts")
    ap.add_argument("--seed", type=int, default=1205)
    ap.add_argument("--fps", type=float, default=10, help="dreamed frames per second at most (the game's: 60 / 6)")
    ap.add_argument("--record", type=Path, help="also write the shown frames to this video")
    ap.add_argument("--headless", type=int, metavar="N", help="no window: dream N frames with the episode's own keys")
    args = ap.parse_args()
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    torch.set_num_threads(4)
    reader = StateReader(args.reader, args.device)
    model, cfg = load_world(args.checkpoint, torch.device(args.device), reader.world_sha256)
    episodes = load_split(cfg)["dev"]
    if not 2 <= args.prefix <= episodes[args.episode].T:
        raise ValueError("The prefix must lie inside the episode")
    pg.display.init()
    pg.display.set_caption("PAC-MAN")
    screen = pg.display.set_mode((224 * SCALE, 288 * SCALE))
    remake = Remake(1, 0)
    game, controls, shown = Game(model, cfg, reader, remake, episodes, args), Controls(), []
    keys = episode_fields(episodes[args.episode])["actions_taken"][args.prefix - 1:]
    paused, running, fresh, due, t = False, True, True, perf_counter(), 0
    while running:
        if fresh:
            screen.blit(pg.transform.scale(pg.surfarray.make_surface(game.frame.transpose(1, 0, 2)), screen.get_size()), (0, 0))
            pg.display.flip()
            if args.record:
                shown.append(game.frame)
        if args.headless:                                               # the episode's own keys, as fast as it runs
            running = t < min(args.headless, len(keys)) and not game.world.terminal
            if running:
                game.step(int(keys[t]))
                t += 1
            continue
        for event in pg.event.get():
            controls.event(event)
            if event.type == pg.QUIT or event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE:
                running = False
            elif event.type == pg.KEYDOWN and event.key == pg.K_SPACE:
                paused = not paused
            elif event.type == pg.KEYDOWN and event.key == pg.K_r:
                game, controls.held, t = Game(model, cfg, reader, remake, episodes, args, game.scene.high), [], 0
        fresh = running and not paused and not game.world.terminal and perf_counter() >= due
        if fresh:
            due = max(due + 1 / args.fps, perf_counter())
            game.step(controls.command)
            t += 1
        else:
            pg.time.wait(2)
    remake.close()
    pg.quit()
    if args.record:
        import imageio
        imageio.mimwrite(args.record, [np.kron(f, np.ones((SCALE, SCALE, 1), np.uint8)) for f in shown], fps=args.fps,
                         quality=9, macro_block_size=8)
    print(f"{t} dreamed frames, score {game.scene.score}")


if __name__ == "__main__":
    main()
