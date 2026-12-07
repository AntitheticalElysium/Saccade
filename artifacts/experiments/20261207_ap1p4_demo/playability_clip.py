"""Render the same input replay with the old display and a slower gliding outline."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D

from .actor_bridge import ActorBridge
from .actor_evidence import Supplement
from .deliver import FULL_READER, RENDER, start_video
from .long_probe import make_cases
from .pellet_stability import PelletDisplay
from .play import COMMANDS, Display, load_reader
from .player_track import ActorTracks
from .sampling_stability import OUT, STOP


def draw_tape(tape, d, score, title, smooth, steps):
    d.reset(SimpleNamespace(score=score, initial_tokens=torch.from_numpy(tape["initial"])))
    for frame in (d.frame,)*5:
        yield RENDER.compose(frame, title, "Level one", "Real opening", False)
    physical = tape["physical"] if "physical" in tape.files else [None]*len(tape["keys"])
    for k, (z, reward, fix, key, learned, h) in enumerate(zip(
            tape["periphery"], tape["rewards"], tape["fixation"], tape["keys"], tape["eye"], physical, strict=True)):
        if k == steps:
            break
        before, target = d.fix, tuple(fix)
        d.fix = target
        d.render(torch.from_numpy(z), float(reward), torch.from_numpy(h) if h is not None else None)
        for r in range(5):
            if smooth and before is not None:
                u = min(1., r/2.4)
                b = u*u*(3-2*u)
                d.fix = tuple(x+(y-x)*b for x,y in zip(before, target, strict=True))
            yield RENDER.compose(d.pixels(True), title, "Learned look" if learned else "Uniform look",
                                 f"Sent {COMMANDS[key]}", False)
        d.fix = target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode")
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--case", default="live")
    p.add_argument("--hidden-reader", action="store_true")
    p.add_argument("--player-only", action="store_true")
    p.add_argument("--track-actors", action="store_true")
    p.add_argument("--actor-head", type=Path, default=OUT/"hidden-reader.pt")
    a = p.parse_args()
    torch.set_num_threads(1)
    cfg = torch.load(STOP, weights_only=False, mmap=True, map_location="cpu")["cfg"]
    episodes = D.load_split(cfg)["dev"]
    name, i, prefix, _ = next(row for row in make_cases(episodes) if row[0] == a.case)
    f = D.episode_fields(episodes[i])
    level = int(f["level"][prefix-1])
    score = float(f["rewards"][:prefix-1].sum())
    reader = load_reader(FULL_READER)
    remake = RENDER.Remake(level, 0)
    marker = "-hidden" if a.hidden_reader else ""
    if a.track_actors:
        marker = "-tracked"
    marker += f"-{name}" if name != "live" else ""
    movie = start_video(OUT / f"playability-{a.mode}{marker}.mp4", 456, fps=30)
    try:
        with np.load(OUT/f"long-stable-{name}.npz") as left, np.load(OUT/f"long-{a.mode}-{name}.npz") as right:
            n = min(len(left["keys"]), len(right["keys"]), a.steps)
            np.testing.assert_array_equal(left["keys"][:n], right["keys"][:n])
            dots = FULL_READER.with_name("pellet-qualified.pt")
            old = Supplement(reader, OUT/"hidden-reader.pt") if a.track_actors else None
            d1 = Display(reader, remake, level, pellets=PelletDisplay(reader, dots),
                         bridge=ActorBridge(1) if a.track_actors else None, supplement=old)
            supplement = Supplement(reader, a.actor_head, a.player_only) if a.hidden_reader or a.track_actors else None
            if supplement and "physical" not in right.files:
                raise ValueError("The replay does not contain physical features")
            d2 = Display(reader, remake, level, pellets=PelletDisplay(reader, dots), bridge=ActorBridge(1),
                         supplement=supplement, tracks=ActorTracks() if a.track_actors else None)
            baseline = "Previous reader" if a.mode == "stable" else "Uniform baseline"
            rows = zip(draw_tape(left, d1, score, baseline, False, n),
                       draw_tape(right, d2, score, "Saccade demo", True, n), strict=True)
            spacer = np.zeros((340, 8, 3), np.uint8)
            for x, y in rows:
                movie.stdin.write(np.concatenate((x, spacer, y), axis=1).tobytes())
    finally:
        remake.close()
        movie.stdin.close()
        if movie.wait():
            raise RuntimeError("Could not encode playability clip")


if __name__ == "__main__":
    main()
