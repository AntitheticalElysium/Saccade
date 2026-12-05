"""Run the trained world one action at a time. Presentation receives copies of outputs."""

import importlib
from dataclasses import dataclass
from types import MethodType

import numpy as np
import torch

from saccade import data as D, model as M, train as T


@dataclass(frozen=True)
class Observation:
    tick: int
    periphery: torch.Tensor
    reward: float
    terminal: bool


def load_world(path, device, expected_digest=None):
    if expected_digest is not None and T.file_sha256(path) != expected_digest:
        raise ValueError("The state reader was fitted to a different checkpoint")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = checkpoint["cfg"]
    if cfg["data"]["corpus"] != "artifacts/pacman_v2" or cfg.get("memory") or cfg["record"].get("denoiser_latest_context"):
        raise ValueError("This display supports native and persistent-context AP1-P v2 checkpoints")
    if cfg.get("fixation", {}).get("predictive_eye"):
        raise ValueError("The checkpoint requires the learned-eye driver")
    model = M.M0(cfg).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"])
    if device.type == "cpu":
        if cfg["belief"].get("mixer") == "mamba3":
            ref = importlib.import_module("artifacts.experiments.20261119_increment_localization.localize")
            for mixer in model.belief.mixers:
                mixer.forward = MethodType(ref.mamba3_cpu, mixer)
        else:
            for mixer in model.belief.mixers:
                mixer.backend = "reference"
    return model, cfg


class WorldSession:
    @torch.inference_mode()
    def __init__(self, model, cfg, episodes, episode, prefix, seed):
        self.model, self.cfg = model, cfg
        self.device = next(model.parameters()).device
        self.persistent = cfg["record"].get("denoiser_persistent_context", False)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.cache = model.denoiser.new_cache()
        self.first = torch.zeros(1, 1, dtype=torch.bool, device=self.device)
        self.tick, self.terminal = 0, False
        if not 2 <= prefix <= episodes[episode].T:
            raise ValueError("Invalid warm prefix for this episode")
        looks = D.fixation_prior(self.rng, (prefix,))
        rows = [[(episode, 1, t, *looks[t]) for t in range(prefix)]]
        packed = T.tensors(D.gather(episodes, rows), self.device)
        self.score = round(float(packed["reward"].sum().item()))
        self.carry = model.belief.initial(1, self.device)
        with T.autocast(self.device, cfg):
            obs = model.perception(packed["frames"], packed["fixation"])
            self.shapes = [part.shape[2:] for part in obs.parts()]
            zero = model.record.zero(1, self.device)
            records, states = model.record.scan(model.record.input(obs.p, obs.g, obs.fix), packed["first"], zero)
            self.record = states[:, -1].clone()
            context = None
            if self.persistent:                                         # Codex's candidate (20261205_pacman_canonical)
                from saccade.persistent_context import make_context
                context = make_context(obs.parts(), cfg["edm"]["shortcut"], self.gen)
                records, noisy_states = model.record.scan(model.record.input(*context[:2], obs.fix), packed["first"], zero)
                self.noisy_record = noisy_states[:, -1].clone()
            embedding = model.belief.percept_embed(obs, states)
            tokens = model.belief.tokens(embedding, packed["reward"], packed["terminated"], packed["action"])
            y, self.carry = model.belief(tokens[:, :-2], self.carry)
            predicted = torch.cat((torch.zeros_like(y[:, :1]), y[:, 1::2]), dim=1)
            memory = model.belief.memory(predicted)
            for t in range(prefix):
                s = slice(t, t + 1)
                self.cache = M.context_pass(model.denoiser, tuple(z[:, s] for z in obs.parts()), packed["prev_action"][:, s],
                                            (memory[:, s], records[:, s]), obs.fix[:, s], self.cache, cfg, self.gen,
                                            **({} if context is None else {"prepared": tuple(z[:, s] for z in context)}))
            self.pending = embedding[:, -1:].clone(), packed["reward"][:, -1:].clone(), packed["terminated"][:, -1:].clone()
            self.initial_tokens = obs.p[0, -1].float().cpu().clone()

    @torch.inference_mode()
    def step(self, command):
        if self.terminal:
            raise ValueError("Reset the world before stepping a completed episode")
        if type(command) is not int or not 0 <= command < self.cfg["data"]["actions"]:
            raise ValueError("Invalid arcade action")
        model, cfg = self.model, self.cfg
        action = torch.full((1, 1), command, device=self.device, dtype=torch.long)
        look = torch.as_tensor(D.fixation_prior(self.rng, (1, 1)), device=self.device)
        with T.autocast(self.device, cfg):
            belief, self.carry = model.belief(model.belief.tokens(*self.pending, action), self.carry)
            predicted = belief[:, -1:]
            record = self.noisy_record if self.persistent else self.record
            memory = model.belief.memory(predicted), record[:, None]
            parts = M.sample(model.denoiser, self.shapes, action, memory, look, self.cache, cfg, self.gen)
            context = None
            if self.persistent:
                from saccade.persistent_context import make_context
                context = make_context(parts, cfg["edm"]["shortcut"], self.gen)
            self.cache = M.context_pass(model.denoiser, parts, action, memory, look, self.cache, cfg, self.gen,
                                        **({} if context is None else {"prepared": context}))
            _, states = model.record.scan(model.record.input(*parts[:2], look), self.first, self.record)
            self.record = states[:, 0]
            if self.persistent:
                _, states_noisy = model.record.scan(model.record.input(*context[:2], look), self.first, self.noisy_record)
                self.noisy_record = states_noisy[:, 0]
            embedding = model.belief.percept_embed(M.Percept(*parts, look), states)
            outcome = model.outcome.features(predicted[:, 0], embedding[:, 0]).float()
            reward = model.outcome.sample_reward(outcome, self.gen)
            terminal = torch.rand(1, device=self.device, generator=self.gen) > model.outcome.cont_logit(outcome, reward).float().sigmoid()
        self.pending = embedding, reward[:, None], terminal[:, None]
        self.tick += 1
        self.terminal = bool(terminal.item())
        return Observation(self.tick, parts[0][0, 0].float().cpu().clone(), float(reward.item()), self.terminal)
