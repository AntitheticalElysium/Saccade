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
    if cfg["data"]["corpus"] != "artifacts/pacman_v2" or cfg.get("memory"):
        raise ValueError("This display supports AP1-P v2 and v3 checkpoints")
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
        self.noisy = cfg["record"].get("noisy_denoiser", False)    # v3: the denoiser's record reads the noisy history
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.cache = model.denoiser.new_cache()
        self.first = torch.zeros(1, 1, dtype=torch.bool, device=self.device)
        self.tick, self.terminal = 0, False
        if not 2 <= prefix <= episodes[episode].T:
            raise ValueError("Invalid warm prefix for this episode")
        looks = D.fixation_prior(self.rng, (prefix,))
        rows = [[(episode, 1, t, *looks[t]) for t in range(prefix)]]
        gathered = D.gather(episodes, rows)
        frames = gathered.pop("frames")                                 # on the host until their piece
        packed = T.tensors(gathered, self.device)
        self.score = round(float(packed["reward"].sum().item()))
        self.carry = model.belief.initial(1, self.device)
        with T.autocast(self.device, cfg):
            # The history in 256-frame pieces (a long game's frames and record states are GBs), the record and Mamba
            # states carried across them; context passes only for the frames the cache keeps (the world test's warm).
            signal = cfg["edm"]["shortcut"]["context_signal"] / model.denoiser.k_max
            keep = max(model.denoiser.window, cfg["data"]["context_prefix"])
            raw = noisy = model.record.zero(1, self.device)
            before, tail = None, []                                     # the belief predicted for a piece's first frame
            for a in range(0, prefix, 256):
                b = min(a + 256, prefix)
                obs = model.perception(torch.as_tensor(frames[:, a:b]).to(self.device), packed["fixation"][:, a:b])
                reads, states = model.record.scan(model.record.input(obs.p, obs.g, obs.fix), packed["first"][:, a:b], raw)
                drawn = None
                if self.noisy:                                          # v3: the committed draws, shared with the cache
                    drawn = M.context_noise(obs.parts(), signal, self.gen)
                    reads, after = model.record.scan(model.record.input(*drawn[:2], obs.fix), packed["first"][:, a:b], noisy)
                    noisy = after[:, -1]
                raw = states[:, -1]
                embedding = model.belief.percept_embed(obs, states)
                tokens = model.belief.tokens(embedding, packed["reward"][:, a:b], packed["terminated"][:, a:b], packed["action"][:, a:b])
                tokens = tokens[:, :-2] if b == prefix else tokens        # the last frame's wait for the first command
                if tokens.shape[1]:
                    y, self.carry = model.belief(tokens, self.carry)
                    nxt = y[:, 1::2]                                    # the belief predicted for each following frame
                else:
                    nxt = before[:, :0]
                before = torch.zeros_like(nxt[:, :1]) if before is None else before
                predicted = torch.cat((before, nxt), 1)                 # for frames a, a + 1, ...
                for t in range(max(a, prefix - keep), b):
                    k = t - a
                    tail.append((tuple(z[:, k:k + 1] for z in obs.parts()), packed["prev_action"][:, t:t + 1],
                                 predicted[:, k:k + 1], reads[:, k:k + 1], obs.fix[:, k:k + 1],
                                 None if drawn is None else tuple(z[:, k:k + 1] for z in drawn)))
                before = predicted[:, -1:]
            self.shapes = [part.shape[2:] for part in obs.parts()]
            self.record, self.noisy_record = raw, noisy
            for parts, pa, pred, read, fix, drawn in tail:
                self.cache = M.context_pass(model.denoiser, parts, pa, (model.belief.memory(pred), read), fix, self.cache, cfg,
                                            self.gen, **({} if drawn is None else {"prepared": drawn}))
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
            record = self.noisy_record if self.noisy else self.record
            memory = model.belief.memory(predicted), record[:, None]
            parts = M.sample(model.denoiser, self.shapes, action, memory, look, self.cache, cfg, self.gen)
            context = None
            if self.noisy:
                context = M.context_noise(parts, cfg["edm"]["shortcut"]["context_signal"] / model.denoiser.k_max, self.gen)
            self.cache = M.context_pass(model.denoiser, parts, action, memory, look, self.cache, cfg, self.gen,
                                        **({} if context is None else {"prepared": context}))
            _, states = model.record.scan(model.record.input(*parts[:2], look), self.first, self.record)
            self.record = states[:, 0]
            if self.noisy:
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
