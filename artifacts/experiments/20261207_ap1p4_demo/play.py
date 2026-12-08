"""Play the v4 world with checkpoint-bound readers and an optional actual-gaze overlay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import cv2
import torch

from saccade import data as D, model as M
from saccade.demo_display.remake import Remake
from saccade.demo_display.state import Scene
from saccade.demo_display.world import Observation

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame as pg

from .temporal_noise import PhysicalNoise
from .actor_bridge import ActorBridge
from .actor_evidence import Capture, Supplement
from .player_track import ActorTracks, actor_choices
from .presented import DisplayContinuity
from .reappearance import Reappearance

OVERLAY = importlib.import_module("artifacts.experiments.20261207_ap1p4_review.look_overlay")
REFIT = importlib.import_module("artifacts.experiments.20261207_ap1p4_2500.readers")
BASE = OVERLAY.DM
Session = OVERLAY.Session
COMMANDS = ("Release", "Up", "Left", "Down", "Right")
STATUS_HEIGHT = 24
GAZE_GLIDE = .080
PLAY_RATES = (5, 6, 8, 10)


def draw_gaze(frame, fix):
    row, col = fix
    cell = frame.shape[0] // M.GRID
    pad = (frame.shape[0] - frame.shape[1]) // 2
    x, y = round((col - 1) * cell - pad), round((row - 1) * cell)
    result = frame.copy()
    cv2.rectangle(result, (x, y), (x + 3*cell - 1, y + 3*cell - 1), (60, 245, 108), 1)
    return result


@dataclass(frozen=True)
class DisplayObservation(Observation):
    physical: torch.Tensor
    glimpse: torch.Tensor | None = None
    fine_hidden: torch.Tensor | None = None


class Controls(BASE.Controls):
    """Hold directions and retain a tap that starts and ends within one model step."""

    def __init__(self):
        super().__init__()
        self.pending_since = None
        self.tap = None

    def event(self, event):
        before = self.command
        pressed = event.type == pg.KEYDOWN and event.key in BASE.KEYS and event.key not in self.held
        super().event(event)
        if event.type == pg.WINDOWFOCUSLOST:
            self.tap = None
        elif pressed:
            self.tap = (self.command, perf_counter())
        if self.command != before:
            self.pending_since = perf_counter()

    def take(self):
        when, self.pending_since = self.pending_since, None
        if self.tap is not None:
            tap, self.tap = self.tap, None
            return tap
        return self.command, when


def opening_episode(episodes):
    """Return a complete level-one game at its first recorded playable frame."""
    for index, episode in enumerate(episodes):
        fields = D.episode_fields(episode)
        if fields.get("stratum") != "complete" or int(fields["level"][0]) != 1:
            continue
        phase = np.asarray(fields["game_state"])
        entered = np.flatnonzero((phase[:-1] == 1) & (phase[1:] == 0)) + 1
        if not len(entered):
            continue
        t = int(entered[0])
        if t < episode.T and not np.any(np.asarray(fields["rewards"][:t])):
            return index, t + 1
    raise ValueError("No complete level-one opening was found in this checkpoint's DEV episodes")


def image_rect(window, frame):
    """Largest centered, undistorted frame inside the area above the controls."""
    width, height = window
    fw, fh = frame
    available = max(1, height - STATUS_HEIGHT)
    scale = min(width / fw, available / fh)
    w, h = max(1, int(fw * scale)), max(1, int(fh * scale))
    rect = pg.Rect(0, 0, w, h)
    rect.center = width // 2, available // 2
    return rect


def load_reader(path):
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    reader = REFIT.RefitReader(path) if "input_matrix" in saved else BASE.StateReader(path)
    reader.bundle_sha256 = REFIT.T.file_sha256(path)
    return reader


class Acquisition(Session):
    def __init__(self, model, cfg, episodes, args, eye):
        super().__init__(model, cfg, episodes, args.episode, args.prefix, args.seed)
        self.learned_eye, self.learned_share = None, 0.
        self.eye_enabled = getattr(args, "published_eye", True)
        self.mixture_rng = np.random.default_rng(args.seed + 42291)
        self.noise = PhysicalNoise(getattr(args, "noise_correlation", .96)) if getattr(args, "stable_sampling", False) else None
        self.guidance = getattr(args, "action_guidance", 1.)
        self.assist_enabled = not getattr(args, "assist_toggle", False)
        self.burst = getattr(args, "action_burst", 0)
        self.capture = getattr(args, "capture_evidence", False)
        self.guide_support = getattr(args, "guide_support", None)
        self.previous_command, self.command_age = 0, 0
        self.learned_look = False
        if eye is not None:
            head, mean, std, temperature, share = eye
            self.mean, self.std = mean.to(self.device), std.to(self.device)
            self.learned_eye = OVERLAY.Eye(model, head, temperature, 1.)
            self.learned_share = share

    def advance(self, command):
        start = perf_counter()
        self.command_age = self.command_age + 1 if command == self.previous_command else 1
        self.previous_command = command
        guided = self.assist_enabled and command and (not self.burst or self.command_age <= self.burst)
        guide = self.guidance if guided else 1.
        capture = Capture() if self.capture else None
        picked = self.learned_eye is not None and self.mixture_rng.random() < self.learned_share
        self.learned_look = picked and self.eye_enabled
        self.eye = self.learned_eye if self.learned_look else None
        if self.noise is None and guide == 1. and capture is None:
            obs = self.step(command)
        else:
            native = M.sample

            def sample(den, *pos, **kwargs):
                def run(den, *args, **kw):
                    if guide != 1.:
                        from .action_guidance import guidance
                        ctx = guidance(den, guide, support=self.guide_support)
                    else:
                        ctx = nullcontext()
                    with ctx:
                        if self.noise is None:
                            return native(den, *args, **kw)
                        return self.noise.sample(native, den, *args, **kw)

                if capture is None:
                    return run(den, *pos, **kwargs)
                return capture.sample(run, den, *pos, cfg=self.cfg, guided=guide != 1., **kwargs)

            with patch.object(M, "sample", sample):
                obs = self.step(command)
        if capture is not None:
            obs = DisplayObservation(obs.tick, obs.periphery, obs.reward, obs.terminal, capture.physical.float().cpu())
        return obs, self.last_fix, perf_counter() - start


class Display:
    def __init__(self, reader, remake, level, temporal=None, pellets=None, bridge=None, supplement=None, tracks=None,
                 lifecycle=None, identity=None, fine_cue=None, continuity=None, response=None):
        self.reader, self.remake, self.level, self.temporal = reader, remake, level, temporal
        self.pellets = pellets
        self.bridge = bridge
        self.supplement = supplement
        self.tracks = tracks
        self.lifecycle = lifecycle
        self.identity, self.fine_cue = identity, fine_cue
        self.continuity = continuity
        self.response = response
        self.reappearance = Reappearance() if continuity is not None or response is not None else None
        self.scene, self.read, self.frame, self.fix = None, None, None, None
        self.last_fix, self.fix_since = None, 0.

    def render(self, tokens, reward=0, physical=None, terminal=False, glimpse=None, fine_hidden=None):
        previous = self.read["pac"] if self.read is not None else None
        if self.temporal is None:
            self.read = self.reader.read(tokens[None], previous=previous)[0]
        else:
            self.read = self.temporal.step(tokens, previous=previous)
        if self.pellets is not None:
            if self.scene.phase == 3 and self.read["phase"] == 1:
                self.pellets.reset()
            self.read["pellets"] = self.pellets.step(tokens)
        state = self.read if self.supplement is None else self.supplement.step(self.read, physical)
        if self.continuity is not None:
            state = self.continuity.phase_evidence(state)
        evidence = None

        def candidates():
            nonlocal evidence
            if evidence is None:
                evidence = actor_choices(self.reader, tokens[None], self.supplement,
                                         None if physical is None else physical[None])[0]
            return evidence

        if self.response is not None:
            state = self.response.step(state, tokens, physical, terminal, candidates)
            self.draw_state(state, reward)
            return
        if self.tracks is not None:
            state = self.tracks.step(state, candidates)
            if self.tracks.tracks[0].status in ("alternate", "held", "reacquired"):
                state["heading"] = None
        elif self.bridge is not None:
            state = self.bridge.step(state)
        if self.lifecycle is not None:
            state = self.lifecycle.update(state, physical, terminal)
        if self.identity is not None:
            cue=(lambda:self.fine_cue.read(tokens,physical,glimpse,fine_hidden,self.fix)) if self.fine_cue is not None else None
            state=self.identity.apply(state,candidates,cue)
        if self.continuity is not None:
            state=self.continuity.step(state,candidates)
        self.draw_state(state, reward)

    def draw_state(self, state, reward):
        scene = self.scene.step(state, reward)
        if self.reappearance is not None:
            scene = self.reappearance.apply(state, scene)
        self.frame = self.remake.draw(scene)

    def reset(self, world):
        high = self.scene.high if self.scene is not None else 0
        self.scene = Scene(self.level, world.score, high)
        self.read, self.fix = None, None
        self.last_fix = None
        if self.temporal is not None:
            self.temporal.reset()
        if self.pellets is not None:
            self.pellets.reset()
        if self.bridge is not None:
            self.bridge.reset()
        if self.tracks is not None:
            self.tracks.reset()
        if self.lifecycle is not None:
            self.lifecycle.reset()
        if self.identity is not None:
            self.identity.reset()
        if self.continuity is not None:
            self.continuity.reset()
        if self.reappearance is not None:
            self.reappearance.reset()
        if self.response is not None:
            self.response.reset(getattr(world, "response_prefix", None))
        self.render(world.initial_tokens)

    def advance(self, obs, fix):
        self.last_fix = self.gaze_at(perf_counter())
        self.fix = fix
        self.fix_since = perf_counter()
        self.render(obs.periphery, obs.reward, getattr(obs, "physical", None), obs.terminal,
                    getattr(obs,"glimpse",None),getattr(obs,"fine_hidden",None))

    def gaze_at(self, now):
        if self.fix is None or self.last_fix is None:
            return self.fix
        blend = min(1., max(0., (now - self.fix_since) / GAZE_GLIDE))
        blend = blend * blend * (3 - 2 * blend)
        return tuple(a + (b - a) * blend for a, b in zip(self.last_fix, self.fix, strict=True))

    def gliding(self, now):
        return self.last_fix is not None and self.last_fix != self.fix and now < self.fix_since + GAZE_GLIDE

    def pixels(self, gaze, *, animate=False):
        fix = self.gaze_at(perf_counter()) if animate else self.fix
        return draw_gaze(self.frame, fix) if gaze and fix is not None else self.frame


class Loop:
    def __init__(self, create, display, screen, fps, gaze, record=False, paused=False):
        self.create, self.display, self.screen = create, display, screen
        self.period = 1 / fps
        self.gaze, self.record = gaze, record
        self.controls = Controls()
        self.durations, self.world_times, self.input_times, self.frames = [], [], [], []
        self.frame_times = []
        self.running, self.paused, self.reset, self.dirty = True, paused, True, False
        self.world, self.future = None, None
        self.tick, self.due, self.state = 0, 0., ""
        self.sent = []
        self.last_command = None
        self.last_sent_at, self.last_paint = 0., 0.
        self.eye_enabled = None
        self.assist_enabled = None
        self.step_mode = False
        self.steps_left = 0
        self.step_input = None
        if not pg.font.get_init():
            pg.font.init()
        self.font = pg.font.Font(None, 20)

    def set_status(self, state):
        if self.controls.tap is not None:
            heading = f"{state} | Queued {COMMANDS[self.controls.tap[0]]}"
        elif self.last_command is not None:
            heading = f"{state} | Sent {COMMANDS[self.last_command]}"
        else:
            heading = state
        if heading != self.state:
            self.state = heading
            self.dirty |= self.display.frame is not None
            default_title = "Saccade imagination (tracked)" if getattr(self.display, "tracks", None) else "Saccade imagination"
            title = getattr(self.world, "title", default_title)
            pg.display.set_caption(f"{title} | {heading}")

    def poll(self):
        for event in pg.event.get():
            self.controls.event(event)
            if event.type == pg.QUIT or event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE:
                self.running = False
            elif event.type in (pg.WINDOWRESIZED, pg.WINDOWSIZECHANGED):
                self.screen = pg.display.get_surface()
                self.dirty = self.display.frame is not None
            elif event.type == pg.KEYDOWN:
                if event.key == pg.K_r:
                    self.reset = True
                    self.controls = Controls()
                    self.steps_left = 0
                    self.step_input = None
                elif event.key == pg.K_SPACE:
                    self.step_mode = False
                    self.steps_left = 0
                    self.step_input = None
                    self.paused = not self.paused
                    self.due = perf_counter()
                elif event.key == pg.K_TAB and not getattr(event, "repeat", False):
                    self.step_mode = not self.step_mode
                    self.paused = self.step_mode
                    self.steps_left = 0
                    self.step_input = None
                    self.due = perf_counter()
                elif (event.key in (pg.K_PERIOD, pg.K_GREATER) and self.step_mode
                      and not self.steps_left and self.future is None and self.world is not None
                      and not self.world.terminal and not getattr(event, "repeat", False)):
                    self.step_input = self.controls.take()
                    self.steps_left = 6 if event.key == pg.K_GREATER or getattr(event, "mod", 0) & pg.KMOD_SHIFT else 1
                    self.due = perf_counter()
                elif event.key == pg.K_g:
                    self.gaze = not self.gaze
                    self.dirty = self.display.frame is not None
                elif event.key == pg.K_e and self.eye_enabled is not None:
                    self.eye_enabled = not self.eye_enabled
                    self.dirty = self.display.frame is not None
                elif event.key == pg.K_c and self.assist_enabled is not None:
                    self.assist_enabled = not self.assist_enabled
                    self.dirty = self.display.frame is not None
                elif event.key in (pg.K_LEFTBRACKET, pg.K_RIGHTBRACKET):
                    faster = event.key == pg.K_RIGHTBRACKET
                    rates = PLAY_RATES if faster else reversed(PLAY_RATES)
                    target = next((r for r in rates if (r > 1/self.period if faster else r < 1/self.period)), None)
                    if target is not None:
                        self.period = 1/target
                        self.due = self.last_sent_at + self.period
                        self.dirty = self.display.frame is not None

    def paint(self, append):
        frame = self.display.pixels(self.gaze, animate=True) if isinstance(self.display, Display) else self.display.pixels(self.gaze)
        surface = pg.surfarray.make_surface(frame.transpose(1, 0, 2))
        rect = image_rect(self.screen.get_size(), surface.get_size())
        self.screen.fill((12, 16, 25))
        self.screen.blit(pg.transform.scale(surface, rect.size), rect.topleft)
        eye_status = "" if self.eye_enabled is None else ("  ·  Eye" if self.eye_enabled else "  ·  Uniform")
        assist_status = "  ·  Assist" if self.assist_enabled else ""
        keys = ". +1 · Shift+. +6 · Tab live" if self.step_mode else "Space / Tab / R / G / [ ]"
        status = self.font.render(f"{self.state}  ·  {1/self.period:g} Hz{eye_status}{assist_status}  ·  {keys}",
                                  True, (226, 231, 243))
        self.screen.blit(status, (max(6, rect.left), self.screen.get_height() - STATUS_HEIGHT + 4))
        pg.display.flip()
        if append and self.record:
            self.frames.append(self.display.pixels(self.gaze))
        self.last_paint = perf_counter()
        self.dirty = False

    def ready(self, world):
        self.world, self.tick, self.due = world, 0, perf_counter()
        self.last_sent_at = 0.
        self.last_command = None
        if (getattr(world, "learned_eye", None) is not None and self.eye_enabled is None
                and getattr(world,"allow_eye_toggle",True)):
            self.eye_enabled = world.eye_enabled
        if getattr(world, "guidance", 1.) != 1. and self.assist_enabled is None:
            self.assist_enabled = world.assist_enabled
        self.display.reset(world)
        self.paint(append=True)
        print(f"Presented starting frame at {self.screen.get_size()}.", flush=True)

    def show(self, reply, started, input_time):
        obs, fix, world_time = reply
        self.tick += 1
        self.display.advance(obs, fix)
        self.paint(append=True)
        now = perf_counter()
        self.world_times.append(world_time)
        self.durations.append(now - started)
        self.frame_times.append(now)
        if input_time is not None:
            self.input_times.append(now - input_time)

    def ready_to_step(self, now):
        # Remove the idle wait after a new direction, without interrupting a model call.
        urgent = self.controls.tap is not None and now >= self.last_sent_at + min(.100, self.period)
        return now >= self.due or urgent

    def live(self):
        # One worker owns the world. Input polling and renderer presentation stay on the main thread.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dream") as worker:
            while self.running:
                self.poll()
                if not self.running:
                    break
                if self.future is not None and self.future.done():
                    kind, started, when = self.task
                    response, self.future = self.future.result(), None
                    if not self.reset:
                        if kind == "reset":
                            self.ready(response)
                        else:
                            self.show(response, started, when)
                if self.future is None:
                    if self.reset:
                        self.reset = False
                        self.world = None
                        self.task = "reset", perf_counter(), None
                        self.future = worker.submit(self.create)
                    elif not self.world.terminal and (
                            (self.step_mode and self.steps_left and perf_counter() >= self.due)
                            or (not self.paused and self.ready_to_step(perf_counter()))):
                        if self.step_mode:
                            cmd, when = self.step_input
                            self.step_input = (cmd, None)
                            self.steps_left -= 1
                        else:
                            cmd, when = self.controls.take()
                        self.last_command = cmd
                        self.sent.append(cmd)
                        started = perf_counter()
                        self.last_sent_at = started
                        self.task = "step", started, when
                        self.due = started + self.period
                        if self.eye_enabled is not None:
                            self.world.eye_enabled = self.eye_enabled
                        if self.assist_enabled is not None:
                            self.world.assist_enabled = self.assist_enabled
                        self.future = worker.submit(self.world.advance, cmd)
                life = getattr(self.display, "lifecycle", None)
                status = ("Starting dream…" if self.world is None else
                          "Game over — R to restart" if self.world.terminal and life is not None else
                          "Dream ended — R to restart" if self.world.terminal else
                          "Step mode" if self.step_mode else
                          "Paused" if self.paused else
                          "Waiting for READY" if life is not None and life.phase == 2 and life.phase_frames >= 40 else
                          "Dying…" if life is not None and life.phase == 2 else
                          "READY" if life is not None and life.phase == 1 else "Playing")
                self.set_status(status)
                now = perf_counter()
                if self.dirty or (self.gaze and isinstance(self.display, Display)
                                  and self.display.gliding(self.last_paint) and now - self.last_paint >= 1/60):
                    self.paint(append=False)
                pg.time.wait(2)

    def headless(self, keys):
        self.ready(self.create())
        for key in keys:
            if self.world.terminal:
                break
            started = perf_counter()
            self.last_command = int(key)
            self.sent.append(self.last_command)
            self.show(self.world.advance(self.last_command), started, None)

    def timing(self):
        def stats(values):
            if not values:
                return {"frames": 0}
            p50, p95 = 1e3 * np.percentile(values, (50, 95))
            return {"frames": len(values), "p50_ms": float(p50), "p95_ms": float(p95)}

        return {"world": stats(self.world_times), "step_to_display": stats(self.durations),
                "non_world": stats([t - w for t, w in zip(self.durations, self.world_times, strict=True)]),
                "input_to_display": stats(self.input_times), "frame_interval": stats(np.diff(self.frame_times).tolist()),
                "rendered_fps_uncapped": 1 / np.mean(self.durations)
                if self.durations else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--reader", required=True, type=Path)
    p.add_argument("--reader-adapter", "--temporal", type=Path, dest="adapter",
                   help="Optional fitted display adapter for this exact reader")
    pellets = p.add_mutually_exclusive_group()
    pellets.add_argument("--pellet-reader", type=Path, help="Qualified pellet reader for this checkpoint")
    pellets.add_argument("--raw-pellets", action="store_true", help="Show the original frame-wise pellet output")
    p.add_argument("--published-eye", action="store_true")
    p.add_argument("--eye-toggle", action="store_true", help="Load the published eye for the E hotkey, starting uniform")
    p.add_argument("--eye-share", type=float, help="Override the checkpoint's published share for a demo comparison")
    p.add_argument("--gaze", action="store_true", help="Start with outline on. G toggles it.")
    p.add_argument("--paused", action="store_true", help="Wait at the starting frame for Space")
    p.add_argument("--stable-sampling", action="store_true", help="Correlate the initial physical noise between frames")
    p.add_argument("--noise-correlation", type=float, default=.96)
    p.add_argument("--action-guidance", type=float, default=1., help="Strength of action guidance on directional commands")
    p.add_argument("--action-burst", type=int, default=0, help="Limit guidance to the first N frames of a new direction")
    p.add_argument("--player-support", action="store_true", help="Focus guidance near the model's player prediction")
    p.add_argument("--assist-toggle", action="store_true", help="Start with guidance off and enable it with C")
    p.add_argument("--bridge-actors", action="store_true", help="Hold a reliable sprite across one missing active frame")
    p.add_argument("--track-actors", action="store_true", help="Associate sprite detections across active frames")
    p.add_argument("--hidden-reader", type=Path, help="Optional checkpoint-matched preprojection actor supplement")
    p.add_argument("--hidden-player-only", action="store_true", help="Use the supplement only for Pac-Man")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--episode", type=int, help="Choose a specific recorded warm start instead of the level-one opening")
    p.add_argument("--prefix", type=int, help="Number of real frames to warm before dreaming")
    p.add_argument("--seed", type=int, default=1205)
    p.add_argument("--scale", type=int, default=2, choices=(1, 2, 3), help="Initial window scale")
    p.add_argument("--fps", type=float, default=6)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--headless", type=int, metavar="N")
    p.add_argument("--record", type=Path)
    p.add_argument("--timing", type=Path)
    args = p.parse_args()
    args.capture_evidence = args.hidden_reader is not None
    if args.fps <= 0 or args.threads <= 0 or args.headless is not None and args.headless < 0:
        p.error("fps and threads must be positive and headless frame count non-negative")
    if not 0 <= args.noise_correlation < 1 or not 1 <= args.action_guidance <= 2:
        p.error("noise correlation must be in [0, 1) and action guidance in [1, 2]")
    if args.action_burst < 0:
        p.error("action-burst must be non-negative")
    if args.hidden_player_only and not args.capture_evidence:
        p.error("--hidden-player-only requires a hidden reader")
    if args.eye_share is not None and (not (args.published_eye or args.eye_toggle) or not 0 <= args.eye_share <= 1):
        p.error("--eye-share requires an eye option and a value between 0 and 1")
    if args.headless is not None:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    torch.set_num_threads(args.threads)
    reader = load_reader(args.reader)
    model, cfg = OVERLAY.PLAY.load(args.checkpoint, torch.device(args.device), reader.world_sha256)
    if args.player_support:
        from .action_guidance import PlayerSupport
        args.guide_support = PlayerSupport(reader, next(model.parameters()).device)
    eps = D.load_split(cfg)["dev"]
    if args.episode is None and args.prefix is None:
        args.episode,args.prefix=opening_episode(eps)
    else:
        args.episode=4 if args.episode is None else args.episode
        args.prefix=96 if args.prefix is None else args.prefix
    if not 0 <= args.episode < len(eps) or not 2 <= args.prefix <= eps[args.episode].T:
        p.error("choose a valid DEV episode and warm prefix")
    eye = OVERLAY.get_eye(args.checkpoint, None) if args.published_eye or args.eye_toggle else None
    if args.eye_share is not None:
        eye = (*eye[:-1], args.eye_share)
    if args.adapter is not None:
        from .temporal import OnlineReader
        temporal = OnlineReader(reader, args.adapter)
    else:
        temporal = None
    default_pellets = args.reader.with_name("pellet-qualified.pt")
    pellet_path = args.pellet_reader or (default_pellets if not args.raw_pellets and default_pellets.exists() else None)
    if pellet_path is not None:
        from .pellet_stability import PelletDisplay
        pellet_display = PelletDisplay(reader, pellet_path)
    else:
        pellet_display = None
    fields = D.episode_fields(eps[args.episode])
    level = int(fields["level"][args.prefix - 1])
    pg.display.init()
    try:
        screen = pg.display.set_mode((224 * args.scale, 288 * args.scale + STATUS_HEIGHT), pg.RESIZABLE)
        remake = Remake(level, 0)
        try:
            bridge = ActorBridge(1) if args.bridge_actors else None
            supplement = Supplement(reader, args.hidden_reader, args.hidden_player_only) if args.capture_evidence else None
            tracks = ActorTracks() if args.track_actors else None
            display = Display(reader, remake, level, temporal, pellet_display, bridge, supplement, tracks)
            loop = Loop(lambda: Acquisition(model, cfg, eps, args, eye), display, screen,
                        args.fps, args.gaze, args.record is not None, args.paused)
            if args.headless is None:
                loop.live()
            else:
                begin = args.prefix - 1
                loop.headless(fields["actions_taken"][begin:begin + args.headless])
        finally:
            remake.close()
    finally:
        pg.quit()
    if args.record:
        import imageio
        imageio.mimwrite(args.record, loop.frames, fps=args.fps, quality=9, macro_block_size=8)
    data = {"world_sha256": reader.world_sha256, "eye_share": eye[-1] if eye else 0,
            "stable_sampling": args.stable_sampling,
            "action_guidance": args.action_guidance, "action_burst": args.action_burst,
            "fps_cap": args.fps, "actor_bridge": args.bridge_actors,
            "actor_tracking": args.track_actors,
            "episode": eps[args.episode].key, "prefix": args.prefix,
            "commands": {k:loop.sent.count(i) for i,k in enumerate(COMMANDS)},
            "pellet_reader": str(pellet_path) if pellet_path is not None else "raw",
            "threads": args.threads, "device": args.device, **loop.timing()}
    if args.timing:
        args.timing.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
