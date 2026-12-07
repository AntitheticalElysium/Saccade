"""Demo prototype that outlines the actual coarse-to-fine fixation on the remake output."""
import argparse
import importlib
import importlib
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import torch

from saccade import chooser as C, gaze_rollout as GR, model as M, predictive_eye as PE, train as T

PLAY = importlib.import_module("artifacts.experiments.20261207_display_bundle.play")
DM, V4 = PLAY.DM, PLAY.S


class Eye:
    def __init__(self, model, state, temperature, fraction):
        self.device = next(model.parameters()).device
        factory = (importlib.import_module("artifacts.experiments.20261207_ap1p4_joint_look.look").LookHead
                   if "query" in state else GR.Head)
        self.head = factory(2 * model.denoiser.W).to(self.device).eval().requires_grad_(False)
        self.head.load_state_dict(state)
        den = model.denoiser
        seq = torch.arange(M.N, device=self.device)
        angles = torch.cat(((seq % M.GRID)[:, None] * den.f_space, (seq // M.GRID)[:, None] * den.f_space), -1)
        angles = torch.cat((angles, angles.new_zeros(1 + den.K, angles.shape[-1])), 0)[None, None, None]
        self.rotary = angles.cos(), angles.sin()
        self.windows, self.centres = C.WIN.to(self.device), C.CENTRES.to(self.device)
        self.temperature, self.fraction = temperature, fraction

    def distribution(self, den, periphery, lighting, action, memory, context, generator, mean, std):
        pc, vc = M.context_noise((periphery, lighting), context / den.k_max, generator)
        code = torch.full_like(action, M.shortcut_code(context, den.k_max.bit_length() - 1, den.k_max))
        features = GR.physical_base(den, pc, vc, memory[1], code, action)
        current = GR.current_tokens(den, features, memory[0], self.rotary)
        windows = GR.take_windows(current, self.windows)
        with torch.autocast(self.device.type, enabled=False):
            return GR.probabilities(self.head, windows, mean, std, self.temperature, self.fraction)

    def choose(self, den, periphery, lighting, action, memory, context, generator, mean, std):
        probability = self.distribution(den, periphery, lighting, action, memory, context, generator, mean, std)
        with torch.autocast(self.device.type, enabled=False):
            draw = torch.rand((len(probability), 1), device=self.device, generator=generator, dtype=torch.float64)
            index = torch.searchsorted(probability.double().cumsum(-1), draw).squeeze(-1).clamp_max(len(self.centres) - 1)
        return self.centres[index, None]


def outline(frame, row, column):
    """The model sees a centred square. The renderer omits its side padding."""
    size = frame.shape[0]
    assert size % M.GRID == 0 and size >= frame.shape[1]
    cell = size // M.GRID
    pad = (size - frame.shape[1]) // 2
    x, y = (column - 1) * cell - pad, (row - 1) * cell
    result = frame.copy()
    cv2.rectangle(result, (x, y), (x + 3 * cell - 1, y + 3 * cell - 1), (60, 245, 108), 1)
    return result


class Session(V4.Session):
    eye_state = None

    def __init__(self, model, cfg, episodes, episode, prefix, seed):
        super().__init__(model, cfg, episodes, episode, prefix, seed)
        self.eye_gen = torch.Generator(device=self.device).manual_seed(seed + 941)
        self.last_fix = None
        self.eye = None
        if self.eye_state is not None:
            head, mean, std, temp, fraction = self.eye_state
            self.eye = Eye(model, head, temp, fraction)
            self.mean, self.std = mean.to(self.device), std.to(self.device)

    def step(self, command):
        native = M.sample

        def capture(den, shapes, action, memory, fix, cache, cfg, gen=None):
            if self.eye is None:
                result = native(den, shapes, action, memory, fix, cache, cfg, gen)
            else:
                context = cfg["edm"]["shortcut"]["context_signal"]

                def choose(p, v):
                    return self.eye.choose(den, p, v, action, memory, context, self.eye_gen, self.mean, self.std)

                result, selected = native(den, shapes, action, memory, fix, cache, cfg, gen, choose=choose)
                fix.copy_(selected)  # Commit and report the same glimpse that the model sampled.
            self.last_fix = tuple(fix[0, 0].tolist())
            return result

        with patch.object(M, "sample", capture):
            return super().step(command)


class Game(DM.Game):
    def step(self, command):
        super().step(command)
        self.frame = outline(self.frame, *self.world.last_fix)


def get_eye(checkpoint, shadow):
    if shadow is not None:
        status = shadow.parent / "preflight.json"
        import json

        manifest = json.loads(status.read_text())
        if T.file_sha256(checkpoint) != manifest["source_sha256"]:
            raise ValueError("The shadow head belongs to another source world")
        state = torch.load(shadow, map_location="cpu", weights_only=True)
        return state["candidate"], state["mean"], state["std"], state["settings"]["temperature"], .8
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = ck.get("fixation_controller")
    if not state or not state["rung"] or not state["served_version"]:
        raise ValueError("This checkpoint has no published eye. Use uniform outline mode.")
    return (state["published"], state["mean"], state["std"], state["settings"]["temperature"],
            PE.RAMP[state["rung"]])


def main():
    parser = argparse.ArgumentParser(add_help=False)
    eyes = parser.add_mutually_exclusive_group()
    eyes.add_argument("--published-eye", action="store_true")
    eyes.add_argument("--preview-shadow", type=Path)
    options, rest = parser.parse_known_args()
    if options.published_eye or options.preview_shadow:
        source = argparse.ArgumentParser(add_help=False)
        source.add_argument("--checkpoint", type=Path, required=True)
        checkpoint, _ = source.parse_known_args(rest)
        Session.eye_state = get_eye(checkpoint.checkpoint, options.preview_shadow)
        print("Eye mode:", "shadow demonstration only" if options.preview_shadow else "published checkpoint", flush=True)
    else:
        print("Eye mode: uniform acquisition", flush=True)
    with patch.object(sys, "argv", [sys.argv[0], *rest]), patch.multiple(DM, load_world=PLAY.load, WorldSession=Session, Game=Game):
        DM.main()


if __name__ == "__main__":
    main()
